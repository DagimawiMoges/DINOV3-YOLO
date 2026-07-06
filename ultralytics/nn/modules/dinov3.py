import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DINOv3(nn.Module):
    """
    DINOv3 (DINOv2 with registers) backbone for YOLOv8.
    Implements Gram Anchoring and Multi-Scale Spatial Reshaping (P3, P4, P5).
    """

    # Standard ImageNet normalization stats expected by DINOv2/v3 backbones.
    # If your dataloader already normalizes with these values, set
    # `normalize_input=False` when constructing this module to avoid
    # double-normalizing.
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        repo_name='facebookresearch/dinov2',
        model_name='dinov2_vits14_reg',
        p3_ch=256,
        p4_ch=512,
        p5_ch=1024,
        normalize_input=True,
    ):
        super().__init__()

        # Load DINO model
        self.backbone = torch.hub.load(repo_name, model_name)

        # Freeze weights
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        self.num_register_tokens = getattr(self.backbone, 'num_register_tokens', 4)

        # Whether to apply ImageNet mean/std normalization before the backbone.
        # DINOv2/v3 was trained on normalized inputs; feeding raw [0,1] pixels
        # (as Ultralytics dataloaders typically produce) can push internal
        # attention activations to extreme values and is a common hidden
        # source of NaNs that shows up as "NaN in patch tokens" below.
        self.normalize_input = normalize_input
        self.register_buffer(
            "mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

        # 2. Gram Anchoring MLP
        reduction = 16
        self.gram_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim // reduction, 1)
        )

        # 3. Multi-Scale Projection Layers
        from ultralytics.nn.modules.conv import Conv, ConvTranspose

        self.p3_proj = Conv(self.embed_dim, p3_ch, 1)
        self.p3_upsample = ConvTranspose(p3_ch, p3_ch, 2, 2)

        # P4: Stride 16
        self.p4_proj = Conv(self.embed_dim, p4_ch, 1)
        self.p4_downsample = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # P5: Stride 32
        self.p5_proj = Conv(self.embed_dim, p5_ch, 1)
        self.p5_downsample = Conv(p5_ch, p5_ch, 3, 2, p=1)

    def train(self, mode=True):
        """Override train to ensure frozen backbone stays in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        B, C, H, W = x.shape

        # Normalize into the distribution DINOv2/v3 was trained on.
        # Skip this if your dataloader/pipeline already normalizes upstream.
        if self.normalize_input:
            x = (x - self.mean) / self.std

        # Pad input to be a multiple of patch size.
        # Using 'replicate' instead of zero-padding avoids injecting a sharp
        # artificial edge into normalized pixel space at the image border.
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        B, C, Hp, Wp = x.shape

        # Forward pass through frozen DINOv2
        with torch.no_grad():
            features = self.backbone.forward_features(x)

        patch_tokens = features['x_norm_patchtokens']

        # Debug check for NaN/Inf directly from the backbone. If this ever
        # fires, the problem is upstream of this module (bad input
        # normalization, corrupt input images, or fp16 overflow inside the
        # backbone itself) rather than in the Gram Anchoring code below.
        if torch.isnan(patch_tokens).any() or torch.isinf(patch_tokens).any():
            print("WARNING: NaN/Inf detected in DINO patch tokens! "
                  "Check input normalization / corrupt images upstream of DINOv3.")

        # Cache for template matching
        self.last_cls_token = features['x_norm_clstoken']
        self.last_patch_tokens = patch_tokens

        # 1. Spatial Reshaping
        # Calculate grid size based on padded shape
        h_patches, w_patches = Hp // self.patch_size, Wp // self.patch_size

        # Cache grid size for template matching
        self.mask_dim = (h_patches, w_patches)

        # Reshape to 2D grid: (B, D, h_patches, w_patches)
        F_spatial = patch_tokens.reshape(
            B, h_patches, w_patches, self.embed_dim
        ).permute(0, 3, 1, 2).contiguous()

        # 2. Gram Anchoring Operation
        # This whole block is forced out of autocast. Summing over N (often
        # 1000-2500+ patches) inside a Gram matrix easily overflows fp16
        # (~65504 max). Casting the *inputs* to fp32 is not enough on its
        # own: if this code still runs under an active autocast context,
        # PyTorch will silently re-cast fp32 tensors back to fp16 before
        # feeding them into nn.Linear (gram_mlp), reintroducing the overflow
        # one step later. Explicitly disabling autocast for this block
        # closes that gap.
        N = h_patches * w_patches
        with torch.autocast(device_type='cuda', enabled=False):
            F_flat32 = F_spatial.float().view(B, self.embed_dim, N)  # (B, D, N)

            # Gram matrix G = (1/N) F F^T -> (B, D, D)
            G = torch.bmm(F_flat32, F_flat32.transpose(1, 2)) / N

            # MLP Bottleneck (guaranteed fp32 here)
            alpha_raw = self.gram_mlp(G)  # (B, D, 1)
            alpha = torch.sigmoid(alpha_raw)

        alpha = alpha.to(F_spatial.dtype).view(B, self.embed_dim, 1, 1)  # (B, D, 1, 1)

        # Anchor the features
        F_anchored = F_spatial * alpha

        # 3. Multi-Scale Projections

        # P3 (Stride 8 target)
        p3_tmp = self.p3_proj(F_anchored)
        p3 = self.p3_upsample(p3_tmp)
        # Force exact YOLO P3 spatial shape (H/8, W/8) via interpolation to handle any rounding errors
        p3_target_size = (math.ceil(H / 8), math.ceil(W / 8))
        if p3.shape[2:] != p3_target_size:
            p3 = F.interpolate(p3, size=p3_target_size, mode='bilinear', align_corners=False)

        # P4 (Stride 16 target)
        p4_tmp = self.p4_proj(F_anchored)
        p4 = self.p4_downsample(p4_tmp)
        # Force exact P4 shape (H/16, W/16)
        p4_target_size = (math.ceil(H / 16), math.ceil(W / 16))
        if p4.shape[2:] != p4_target_size:
            p4 = F.interpolate(p4, size=p4_target_size, mode='bilinear', align_corners=False)

        # P5 (Stride 32 target)
        p5_tmp = self.p5_proj(F_anchored)
        p5 = self.p5_downsample(p5_tmp)
        # Force exact P5 shape (H/32, W/32)
        p5_target_size = (math.ceil(H / 32), math.ceil(W / 32))
        if p5.shape[2:] != p5_target_size:
            p5 = F.interpolate(p5, size=p5_target_size, mode='bilinear', align_corners=False)

        return [p3, p4, p5]
