import torch
import torch.nn as nn
from mamba_ssm import Mamba  # Make sure this is installed
from fvcore.nn import FlopCountAnalysis

# ==================== BASIC BUILDING BLOCKS ====================

class EnDoubleConv(nn.Module):
    """Encoder double conv: ReConv -> LiConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.re_conv = nn.Conv3d(in_channels, out_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.depthwise = nn.Conv3d(out_channels, out_channels, 3, 1, 1, groups=out_channels)
        self.pointwise = nn.Conv3d(out_channels, out_channels, 1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.relu1(self.bn1(self.re_conv(x)))
        x = self.relu2(self.bn2(self.pointwise(self.depthwise(x))))
        return x

class DeDoubleConv(nn.Module):
    """Decoder double conv: LiConv -> ReConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.depthwise = nn.Conv3d(in_channels, in_channels, 3, 1, 1, groups=in_channels)
        self.pointwise = nn.Conv3d(in_channels, out_channels, 1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.re_conv = nn.Conv3d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.relu1(self.bn1(self.pointwise(self.depthwise(x))))
        x = self.relu2(self.bn2(self.re_conv(x)))
        return x

# ==================== MAMBA MODULE ====================

class ProposedMambaModule(nn.Module):
    def __init__(self, channels, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.channels = channels
        self.mamba_z = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_x = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_y = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gate_conv = nn.Conv3d(channels*3, 3, 1)
        self.gate_softmax = nn.Softmax(dim=1)
        self.fusion_proj = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
    
    def predictive_entropy(self, features):
        return torch.var(features, dim=1, keepdim=True)
    
    def forward(self, x):
        B, C, D, H, W = x.shape
        x_flat = x.reshape(B, C, -1).permute(0, 2, 1)
        x_norm = self.norm(x_flat)
        features_z = self.mamba_z(x_norm).permute(0, 2, 1).reshape(B, C, D, H, W)
        uncertainty_map = self.predictive_entropy(features_z)
        uncertain_mask = uncertainty_map > uncertainty_map.mean()
        features_x_3d = torch.zeros_like(features_z)
        features_y_3d = torch.zeros_like(features_z)
        if uncertain_mask.any():
            batch_indices, _, d_indices, h_indices, w_indices = torch.nonzero(uncertain_mask, as_tuple=True)
            for b in range(B):
                batch_mask = (batch_indices == b)
                if not batch_mask.any(): continue
                batch_features = features_z[b]
                features_x_processed = self.mamba_x(
                    self.norm(batch_features.permute(0,2,3,1).reshape(C,-1).permute(1,0).unsqueeze(0))
                )
                features_x_3d[b] = features_x_processed.permute(0,2,1).reshape(1,C,H,W,D).permute(0,1,4,2,3).squeeze(0)
                features_y_processed = self.mamba_y(
                    self.norm(batch_features.permute(0,1,3,2).reshape(C,-1).permute(1,0).unsqueeze(0))
                )
                features_y_3d[b] = features_y_processed.permute(0,2,1).reshape(1,C,D,W,H).permute(0,1,2,4,3).squeeze(0)
        features_all = torch.cat([features_z, features_x_3d, features_y_3d], dim=1)
        gating_weights = self.gate_softmax(self.gate_conv(features_all))
        fused = (gating_weights[:,0:1]*features_z + 
                 gating_weights[:,1:2]*features_x_3d +
                 gating_weights[:,2:3]*features_y_3d)
        fused_flat = fused.reshape(B, C, -1).permute(0,2,1)
        output_flat = self.fusion_proj(fused_flat) + x_flat
        output = output_flat.permute(0,2,1).reshape(B,C,D,H,W)
        return output

# ==================== COMPLETE MODEL ====================

class HierarchicalDirectionalMambaUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, features=[32,64,128,256]):
        super().__init__()
        self.enc1_conv = EnDoubleConv(in_channels, features[0]); self.enc1_pool = nn.MaxPool3d(2)
        self.enc2_conv = EnDoubleConv(features[0], features[1]); self.enc2_pool = nn.MaxPool3d(2)
        self.enc3_conv = EnDoubleConv(features[1], features[2]); self.enc3_mamba = ProposedMambaModule(features[2], d_state=32, expand=4); self.enc3_pool = nn.MaxPool3d(2)
        self.enc4_conv = EnDoubleConv(features[2], features[3]); self.enc4_mamba = ProposedMambaModule(features[3], d_state=32, expand=4); self.enc4_pool = nn.MaxPool3d(2)
        self.bottleneck_mamba = ProposedMambaModule(features[3], d_state=32, expand=4)
        self.dec4_transconv = nn.ConvTranspose3d(features[3], features[3], 2, 2)
        self.dec4_conv = DeDoubleConv(features[3]*2, features[2]); self.dec4_mamba = ProposedMambaModule(features[2], d_state=32, expand=4)
        self.dec3_transconv = nn.ConvTranspose3d(features[2], features[2], 2, 2)
        self.dec3_conv = DeDoubleConv(features[2]*2, features[1]); self.dec3_mamba = ProposedMambaModule(features[1], d_state=32, expand=4)
        self.dec2_transconv = nn.ConvTranspose3d(features[1], features[1], 2, 2)
        self.dec2_conv = DeDoubleConv(features[1]*2, features[0])
        self.dec1_transconv = nn.ConvTranspose3d(features[0], features[0], 2, 2)
        self.dec1_conv = DeDoubleConv(features[0]*2, features[0]//2)
        self.seg_head = nn.Conv3d(features[0]//2, num_classes, 1)

    def forward(self, x):
        x1 = self.enc1_conv(x); x1_pool = self.enc1_pool(x1)
        x2 = self.enc2_conv(x1_pool); x2_pool = self.enc2_pool(x2)
        x3 = self.enc3_conv(x2_pool); x3 = self.enc3_mamba(x3); x3_pool = self.enc3_pool(x3)
        x4 = self.enc4_conv(x3_pool); x4 = self.enc4_mamba(x4); x4_pool = self.enc4_pool(x4)
        bottleneck = self.bottleneck_mamba(x4_pool)
        d4 = self.dec4_transconv(bottleneck); d4 = torch.cat([d4, x4], dim=1); d4 = self.dec4_conv(d4); d4 = self.dec4_mamba(d4)
        d3 = self.dec3_transconv(d4); d3 = torch.cat([d3, x3], dim=1); d3 = self.dec3_conv(d3); d3 = self.dec3_mamba(d3)
        d2 = self.dec2_transconv(d3); d2 = torch.cat([d2, x2], dim=1); d2 = self.dec2_conv(d2)
        d1 = self.dec1_transconv(d2); d1 = torch.cat([d1, x1], dim=1); d1 = self.dec1_conv(d1)
        return self.seg_head(d1)

# ==================== MODEL SUMMARY FUNCTION ====================

def print_model_summary(model, input_size=(1,128,128,128)):
    summary = []

    def hook_fn(module, input, output):
        class_name = module.__class__.__name__
        if isinstance(output, torch.Tensor):
            out_shape = tuple(output.shape[1:])  # skip batch
        else:
            return
        summary.append({
            'layer': class_name,
            'output_shape': out_shape
        })

    hooks = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(hook_fn))
    
    device = next(model.parameters()).device
    x = torch.randn(*((1,) + input_size)).to(device)
    
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()
    
    print(f"{'Layer Name':<25} {'Output Size (C×D×H×W)':<25} Notes")
    print("="*70)
    for s in summary:
        layer = s['layer']
        out_shape = "×".join(map(str, s['output_shape']))
        notes = ""
        if 'Conv3d' in layer:
            notes = "3D Conv"
        elif 'ConvTranspose3d' in layer:
            notes = "3D TransConv/Upsample"
        elif 'Mamba' in layer:
            notes = "Proposed Mamba"
        elif 'Linear' in layer:
            notes = "Linear"
        elif 'BatchNorm3d' in layer:
            notes = "BatchNorm3d"
        elif 'ReLU' in layer:
            notes = "ReLU"
        elif 'MaxPool3d' in layer:
            notes = "3D MaxPool"
        print(f"{layer:<25} {out_shape:<25} {notes}")

# ==================== TEST FLOPS & SUMMARY ====================

def test_model_with_total_flops():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HierarchicalDirectionalMambaUNet().to(device)
    
    x = torch.randn(1, 1, 128, 128, 128).to(device)
    
    with torch.no_grad():
        output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    flops = FlopCountAnalysis(model, x)
    total_flops = flops.total()
    print(f"Total FLOPs: {total_flops:,}")
    print(f"Total GFLOPs: {total_flops/1e9:.2f} GFLOPs")

if __name__ == "__main__":
    # Compute FLOPs and GFLOPs
    test_model_with_total_flops()

    # Print detailed model summary
    print("\nMODEL SUMMARY:\n")
    model = HierarchicalDirectionalMambaUNet().to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    print_model_summary(model, input_size=(1,128,128,128))