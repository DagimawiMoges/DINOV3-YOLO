import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2(nn.Module):
    """
    DINOv2 (patch14) backbone for YOLOv8.
    Implements Gram Anchoring and Multi-Scale Spatial Reshaping (P3, P4, P5).

    IMPORTANT: imgsz must be a multiple of 28 (e.g. 616, 644, 672...).
    At patch14, this guarantees P3/P4/P5 all land exactly on integer grids 
    with no padding or interpolation required during 2x up/down sampling:
      - P4 (stride 14) == native patch grid, no resize.
      - P5 (stride 28) == native grid downsampled exactly 2x.
      - P3 (stride 7)  == native grid upsampled exactly 2x.
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_name='dinov2_vits14_reg',
        p3_ch=256, p4_ch=512, p5_ch=1024,
        normalize_input=True,
    ):
        super().__init__()

        # Load from Torch Hub instead of Transformers for DINOv2
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)

        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size  # 14

        self.normalize_input = normalize_input
        self.register_buffer(
            "mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

        # Gram Anchoring MLP
        reduction = 16
        self.gram_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim // reduction, 1)
        )

        # Multi-Scale Projection Layers
        from ultralytics.nn.modules.conv import Conv, ConvTranspose

        # P3: native grid upsampled exactly 2x (stride 7)
        self.p3_proj = Conv(self.embed_dim, p3_ch, 1)
        self.p3_upsample = ConvTranspose(p3_ch, p3_ch, 2, 2)

        # P4: native grid, no resize (stride 14)
        self.p4_proj = Conv(self.embed_dim, p4_ch, 1)

        # P5: native grid downsampled exactly 2x (stride 28)
        self.p5_proj = Conv(self.embed_dim, p5_ch, 1)
        self.p5_downsample = nn.MaxPool2d(kernel_size=2, stride=2)

    def train(self, mode=True):
        """Override train to ensure frozen backbone stays in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        B, C, H, W = x.shape

        # Auto-pad to multiples of 28 to ensure exact P3/P4/P5 strides
        pad_h = (28 - H % 28) % 28
        pad_w = (28 - W % 28) % 28
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            _, _, H, W = x.shape

        if self.normalize_input:
            x = (x - self.mean) / self.std

        # Forward pass through frozen DINOv2
        with torch.no_grad():
            features = self.backbone.forward_features(x)
            patch_tokens = features['x_norm_patchtokens']
            self.last_cls_token = features['x_norm_clstoken']

        if torch.isnan(patch_tokens).any() or torch.isinf(patch_tokens).any():
            print("WARNING: NaN/Inf detected in DINO patch tokens! "
                  "Check input normalization / corrupt images upstream of DINOv2.")

        self.last_patch_tokens = patch_tokens

        # Native patch grid — exact, no rounding, since H/W are multiples of 28
        h_patches, w_patches = H // self.patch_size, W // self.patch_size
        self.mask_dim = (h_patches, w_patches)

        # Reshape to 2D grid: (B, D, h_patches, w_patches)
        F_spatial = patch_tokens.reshape(
            B, h_patches, w_patches, self.embed_dim
        ).permute(0, 3, 1, 2).contiguous()

        # Gram Anchoring Operation — forced fp32, isolated from autocast
        N = h_patches * w_patches
        with torch.autocast(device_type='cuda', enabled=False):
            F_flat32 = F_spatial.float().view(B, self.embed_dim, N)
            G = torch.bmm(F_flat32, F_flat32.transpose(1, 2)) / N
            
            # Match the linear layer dtype (which might be FP16 during validation)
            G = G.to(self.gram_mlp[0].weight.dtype)
            
            alpha_raw = self.gram_mlp(G)
            alpha = torch.sigmoid(alpha_raw)

        alpha = alpha.to(F_spatial.dtype).view(B, self.embed_dim, 1, 1)
        F_anchored = F_spatial * alpha

        # Multi-Scale Projections — no interpolation needed, exact strides
        p3 = self.p3_upsample(self.p3_proj(F_anchored))          # stride 7, exact
        p4 = self.p4_proj(F_anchored)                             # stride 14, native
        p5 = self.p5_downsample(self.p5_proj(F_anchored))         # stride 28, exact

        return [p3, p4, p5]
