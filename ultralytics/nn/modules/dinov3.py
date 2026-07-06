import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DINOv3(nn.Module):
    """
    DINOv3 (DINOv2 with registers) backbone for YOLOv8.
    Implements Gram Anchoring and Multi-Scale Spatial Reshaping (P3, P4, P5).
    """
    def __init__(self, repo_name='facebookresearch/dinov2', model_name='dinov2_vits14_reg', p3_ch=256, p4_ch=512, p5_ch=1024):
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
        """Override train to ensure backbone stays in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        B, C, H, W = x.shape
        
        # Pad input to be a multiple of patch size
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
            
        B, C, Hp, Wp = x.shape
        
        # Forward pass through frozen DINOv2
        with torch.no_grad():
            features = self.backbone.forward_features(x)
            
        # Debug check for NaN features directly from the backbone
        if torch.isnan(features['x_norm_patchtokens']).any() or torch.isinf(features['x_norm_patchtokens']).any():
            print("WARNING: NaN/Inf detected in DINO patch tokens! Check input normalization.")
            
        # Cache for template matching
        self.last_cls_token = features['x_norm_clstoken']
        self.last_patch_tokens = features['x_norm_patchtokens']
            
        # 1. Spatial Reshaping
        # Extract patch tokens
        # x_norm_patchtokens shape: (B, N, D)
        patch_tokens = features['x_norm_patchtokens']
        
        # Calculate grid size based on padded shape
        h_patches, w_patches = Hp // self.patch_size, Wp // self.patch_size
        
        # Cache grid size for template matching
        self.mask_dim = (h_patches, w_patches)
        
        # Reshape to 2D grid: (B, D, h_patches, w_patches)
        F_spatial = patch_tokens.reshape(B, h_patches, w_patches, self.embed_dim).permute(0, 3, 1, 2).contiguous()
        
        # 2. Gram Anchoring Operation
        N = h_patches * w_patches
        F_flat = F_spatial.view(B, self.embed_dim, N) # (B, D, N)
        
        # Compute Gram matrix G = (1/N) F F^T -> (B, D, D)
        # Cast to float32 to prevent FP16 overflow when summing N items
        G = torch.bmm(F_flat.float(), F_flat.transpose(1, 2).float()) / N
        
        # MLP Bottleneck
        # G is (B, D, D). Apply MLP over the last dimension D
        alpha_raw = self.gram_mlp(G) # (B, D, 1)
        alpha = torch.sigmoid(alpha_raw).to(F_spatial.dtype).view(B, self.embed_dim, 1, 1) # (B, D, 1, 1)
        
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
