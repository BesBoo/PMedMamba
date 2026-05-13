"""
PVMedMamba V2_Improved.py 
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except:
    selective_scan_fn = None


class ECAModule(nn.Module):
    """
    Efficient Channel Attention (ECA) Module.
    
    Lightweight channel attention without dimension reduction.
    Uses 1D convolution for local cross-channel interaction.
    
    Reference: ECA-Net: Efficient Channel Attention (Wang et al., 2020)
    
    Why it improves AUC:
    - Helps model focus on discriminative channels
    - Minimal computational overhead (~0.2% param increase)
    """
    def __init__(self, channels, gamma=2, b=1):
        """
        Args:
            channels: Number of input channels
            gamma, b: Parameters for adaptive kernel size
        """
        super().__init__()
        # Adaptive kernel size based on channel count
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1  # Ensure odd kernel size
        k = max(3, k)  # Minimum kernel size of 3
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) tensor
        Returns:
            (B, C, H, W) attention-weighted tensor
        """
        # Global average pooling
        y = self.avg_pool(x)  # (B, C, 1, 1)
        
        # 1D convolution for channel interaction
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv(y)  # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        
        # Sigmoid activation and channel-wise multiplication
        return x * self.sigmoid(y)


class SEModule(nn.Module):
    """
    Squeeze-and-Excitation (SE) Module.
    
    Channel attention with explicit squeeze and excitation.
    
    Reference: Squeeze-and-Excitation Networks (Hu et al., 2018)
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(channels // reduction, 8)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) tensor
        Returns:
            (B, C, H, W) attention-weighted tensor
        """
        B, C, H, W = x.shape
        y = self.avg_pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y


class SpatialChannelAttention(nn.Module):
    """
    Combined Spatial and Channel Attention for feature recalibration.
    Lightweight module that enhances both spatial and channel importance.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel attention (SE-style)
        reduced = max(channels // reduction, 8)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_att = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        # Fusion weight
        self.gate = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) tensor
        """
        B, C, H, W = x.shape
        
        # Channel attention
        ca = self.channel_att(x).view(B, C, 1, 1)
        x_ca = x * ca
        
        # Spatial attention
        sa = self.spatial_att(x)
        x_sa = x * sa
        
        # Gated combination
        gate = torch.sigmoid(self.gate)
        return gate * x_ca + (1 - gate) * x_sa



class MultiScaleSegmentSSM(nn.Module):
    """
    IMPROVED: Multi-scale SSM with adaptive receptive fields
    """
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        
        # Multi-scale local convolutions
        self.local_conv_small = nn.Conv2d(
            self.d_inner, self.d_inner, 
            kernel_size=3, padding=1, groups=self.d_inner
        )
        self.local_conv_medium = nn.Conv2d(
            self.d_inner, self.d_inner,
            kernel_size=5, padding=2, groups=self.d_inner
        )
        self.local_conv_large = nn.Conv2d(
            self.d_inner, self.d_inner,
            kernel_size=7, padding=3, groups=self.d_inner
        )
        
        # Scale attention
        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.d_inner * 3, self.d_inner // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.d_inner // 4, 3, 1),
            nn.Softmax(dim=1)
        )
        
        num_groups = min(32, self.d_inner)
        while self.d_inner % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, self.d_inner)
        self.act = nn.SiLU()
        
        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = self._init_dt_proj()
        self.A_log = self._init_A_log()
        self.D = self._init_D()
    
    def _init_dt_proj(self):
        dt_rank, d_inner = self.dt_rank, self.d_inner
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        dt_init_std = dt_rank**-0.5
        nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj
    
    def _init_A_log(self):
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        A_log = torch.log(A)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log
    
    def _init_D(self):
        D = nn.Parameter(torch.ones(self.d_inner))
        D._no_weight_decay = True
        return D
    
    def forward(self, x, H_seg, W_seg):
        B, L, C = x.shape
        
        # Reshape to 2D
        x_2d = x.permute(0, 2, 1).view(B, C, H_seg, W_seg)
        
        # Multi-scale convolutions
        feat_small = self.local_conv_small(x_2d)
        feat_medium = self.local_conv_medium(x_2d)
        feat_large = self.local_conv_large(x_2d)
        
        # Adaptive fusion
        feat_concat = torch.cat([feat_small, feat_medium, feat_large], dim=1)
        scale_weights = self.scale_attention(feat_concat)
        
        x_2d = (feat_small * scale_weights[:, 0:1] + 
                feat_medium * scale_weights[:, 1:2] + 
                feat_large * scale_weights[:, 2:3])
        
        x_2d = self.norm(x_2d)
        x_2d = self.act(x_2d)
        x = x_2d.flatten(2).permute(0, 2, 1)
        
        # SSM processing
        x_dbl = self.x_proj(x)
        dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt)
        
        x_scan = x.permute(0, 2, 1)
        dt = dt.permute(0, 2, 1)
        
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        
        if selective_scan_fn is not None:
            try:
                out = selective_scan_fn(
                    x_scan, dt, A, B_param.contiguous(), C_param.contiguous(), D,
                    z=None, delta_bias=None, delta_softplus=True, return_last_state=False
                )
            except Exception:
                out = self._selective_scan_ref(x_scan, dt, A, B_param, C_param, D)
        else:
            out = self._selective_scan_ref(x_scan, dt, A, B_param, C_param, D)
        
        return out.permute(0, 2, 1)
    
    def _selective_scan_ref(self, u, delta, A, B, C, D):
        B_batch, C_dim, L = u.shape
        d_state = A.shape[1]
        
        u = u.float()
        delta = F.softplus(delta.float())
        
        x = torch.zeros(B_batch, C_dim, d_state, device=u.device, dtype=torch.float32)
        ys = []
        
        deltaA = torch.exp(torch.einsum('bcl,cn->bcln', delta, A))
        deltaB_u = torch.einsum('bcl,bln,bcl->bcln', delta, B, u)
        
        for i in range(L):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            y = torch.einsum('bcn,bn->bc', x, C[:, i])
            ys.append(y)
        
        y = torch.stack(ys, dim=2)
        return y + u * D.view(1, -1, 1)


class CrossSegmentAttentionAggregation(nn.Module):
    """
    IMPROVED: Cross-attention based aggregation (FIXED: dynamic num_segments)
    """
    def __init__(self, d_model, num_segments, num_heads=8):
        super().__init__()
        self.num_segments = num_segments
        self.num_heads = num_heads
        
        # Multi-head cross-attention
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Refinement
        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model * 2, 3, padding=1, groups=d_model),
            nn.GroupNorm(min(32, d_model), d_model * 2),
            nn.GELU(),
            nn.Conv2d(d_model * 2, d_model, 1),
        )
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, segment_outputs, conv_features, H, W):
        B = segment_outputs[0].shape[0]
        C = segment_outputs[0].shape[3]
        
        actual_num_segments = len(segment_outputs)
        
        # Upsample all segments to target size
        upsampled = []
        for seg_out in segment_outputs:
            if seg_out.shape[1] != H or seg_out.shape[2] != W:
                seg_up = F.interpolate(
                    seg_out.permute(0, 3, 1, 2),
                    size=(H, W),
                    mode='bilinear',
                    align_corners=False
                )
            else:
                seg_up = seg_out.permute(0, 3, 1, 2)
            upsampled.append(seg_up)
        
        # Stack segments: (B, actual_num_seg, C, H, W)
        stacked = torch.stack(upsampled, dim=1)
        
        # Global pooling for each segment: (B, actual_num_seg, C)
        seg_tokens = F.adaptive_avg_pool2d(
            stacked.flatten(0, 1), 1
        ).squeeze(-1).squeeze(-1).view(B, actual_num_segments, C)
        
        # Use learnable embeddings if match, else interpolate or skip
        if actual_num_segments == self.num_segments and hasattr(self, 'segment_embed'):
            seg_tokens = seg_tokens + self.segment_embed
        else:
            # Create on-the-fly position encoding
            pos_embed = torch.zeros(1, actual_num_segments, C, device=seg_tokens.device)
            # Simple position encoding
            position = torch.arange(actual_num_segments, device=seg_tokens.device).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, C, 2, device=seg_tokens.device).float() * 
                                -(math.log(10000.0) / C))
            pos_embed[0, :, 0::2] = torch.sin(position * div_term)
            pos_embed[0, :, 1::2] = torch.cos(position * div_term)
            seg_tokens = seg_tokens + pos_embed
        
        # Cross-attention
        query = self.query_proj(seg_tokens.mean(dim=1, keepdim=True))
        key = self.key_proj(seg_tokens)
        value = self.value_proj(seg_tokens)
        
        # Multi-head attention
        B_attn, N, C_attn = query.shape
        head_dim = C_attn // self.num_heads
        
        query = query.reshape(B_attn, N, self.num_heads, head_dim).permute(0, 2, 1, 3)
        key = key.reshape(B_attn, actual_num_segments, self.num_heads, head_dim).permute(0, 2, 1, 3)
        value = value.reshape(B_attn, actual_num_segments, self.num_heads, head_dim).permute(0, 2, 1, 3)
        
        attn = (query @ key.transpose(-2, -1)) * (head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        
        out = (attn @ value).permute(0, 2, 1, 3).reshape(B_attn, N, C_attn)
        out = self.out_proj(out).squeeze(1)
        
        # Broadcast to spatial dimensions
        out = out.view(B, C, 1, 1).expand(B, C, H, W)
        
        # Weighted aggregation of original segments
        attn_weights = attn.mean(dim=1).squeeze(1)
        aggregated = (stacked * attn_weights.view(B, actual_num_segments, 1, 1, 1)).sum(dim=1)
        
        # Combine
        out = out + aggregated
        out = self.refine(out)
        
        return out.permute(0, 2, 3, 1)


class EnhancedPSSM_A(nn.Module):
    """IMPROVED: Better segment strategy and overlap"""
    def __init__(
        self,
        d_model,
        d_state=16,
        expand=2,
        num_segments=4,
        segment_overlap=0.4,
        dropout=0.,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.num_segments = num_segments
        self.segment_overlap = segment_overlap
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        self.conv2d = nn.Conv2d(
            self.d_inner, self.d_inner,
            kernel_size=3, padding=1, groups=self.d_inner
        )
        self.act = nn.SiLU()
        
        # Multi-scale SSMs
        self.segment_ssms = nn.ModuleList([
            MultiScaleSegmentSSM(
                d_model=self.d_inner,
                d_state=d_state,
                expand=1,
                **kwargs
            )
            for _ in range(num_segments)
        ])
        
        # Attention-based aggregation
        self.aggregation = CrossSegmentAttentionAggregation(
            d_model=self.d_inner,
            num_segments=num_segments,
            num_heads=8
        )
        
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
    
    def create_segments(self, x, H, W):
        B, C, _, _ = x.shape
        num_seg_per_side = int(math.sqrt(self.num_segments))
        
        seg_h = H // num_seg_per_side
        seg_w = W // num_seg_per_side
        
        overlap_h = int(seg_h * self.segment_overlap)
        overlap_w = int(seg_w * self.segment_overlap)
        
        segments = []
        for i in range(num_seg_per_side):
            for j in range(num_seg_per_side):
                h_start = max(0, i * seg_h - overlap_h)
                h_end = min(H, (i + 1) * seg_h + overlap_h)
                w_start = max(0, j * seg_w - overlap_w)
                w_end = min(W, (j + 1) * seg_w + overlap_w)
                
                segment = x[:, :, h_start:h_end, w_start:w_end]
                segments.append(segment)
        
        return segments
    
    def forward(self, x, **kwargs):
        B, H, W, C = x.shape
        
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)
        
        x_inner = x_inner.permute(0, 3, 1, 2)
        x_conv = self.act(self.conv2d(x_inner))
        
        segments = self.create_segments(x_conv, H, W)
        
        segment_outputs = []
        for seg_idx, segment in enumerate(segments):
            B_s, C_s, H_s, W_s = segment.shape
            seg_flat = segment.flatten(2).permute(0, 2, 1)
            
            seg_ssm_idx = seg_idx % len(self.segment_ssms)
            seg_out = self.segment_ssms[seg_ssm_idx](seg_flat, H_s, W_s)
            
            seg_out = seg_out.permute(0, 2, 1).view(B_s, C_s, H_s, W_s)
            seg_out = seg_out.permute(0, 2, 3, 1)
            segment_outputs.append(seg_out)
        
        conv_features = x_conv.permute(0, 2, 3, 1)
        y = self.aggregation(segment_outputs, conv_features, H, W)
        
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out



class EnhancedGatedCNNBlock(nn.Module):
    def __init__(
        self,
        dim,
        kernel_size=7,
        expansion_ratio=2.0,
        drop_path=0.,
        layer_scale_init=1e-6,
    ):
        super().__init__()
        padding = kernel_size // 2
        
        # Depthwise conv
        self.dwconv = nn.Conv2d(
            dim, dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim
        )
        
        # Pointwise conv for channel mixing
        self.pwconv1 = nn.Linear(dim, dim * 2)
        
        # Spatial gating
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, 1, 1),
            nn.Sigmoid()
        )
        
        # FFN
        hidden_dim = int(dim * expansion_ratio)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim * 2),
        )
        self.ffn_out = nn.Linear(hidden_dim, dim)
        
        # Layer scales
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init * torch.ones(dim), requires_grad=True
        ) if layer_scale_init > 0 else None
        
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init * torch.ones(dim), requires_grad=True
        ) if layer_scale_init > 0 else None
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # Skip connection gate
        self.skip_gate = nn.Parameter(torch.ones(1))
    
    def forward(self, x):
        input = x
        B, H, W, C = x.shape
        
        # Spatial mixing
        x_spatial = x.permute(0, 3, 1, 2)
        x_spatial = self.dwconv(x_spatial)
        
        # Spatial gating
        spatial_gate = self.spatial_gate(x_spatial)
        x_spatial = x_spatial * spatial_gate
        
        x_spatial = x_spatial.permute(0, 2, 3, 1)
        
        # Channel mixing with gating
        channel_mixed = self.pwconv1(x_spatial)
        value, gate = channel_mixed.chunk(2, dim=-1)
        channel_out = value * F.silu(gate)
        
        if self.layer_scale_1 is not None:
            channel_out = self.layer_scale_1 * channel_out
        
        x = input * self.skip_gate + self.drop_path(channel_out)
        
        # FFN
        ffn_input = x
        ffn_mixed = self.ffn(x)
        value, gate = ffn_mixed.chunk(2, dim=-1)
        ffn_out = self.ffn_out(value * F.silu(gate))
        
        if self.layer_scale_2 is not None:
            ffn_out = self.layer_scale_2 * ffn_out
        
        x = ffn_input + self.drop_path(ffn_out)
        
        return x


class ResidualFeatureFusion(nn.Module):
    """
    ENHANCED: Feature fusion with attention-based recalibration.
    
    Key improvements:
    1. ECA attention for per-branch feature calibration
    2. Learnable branch importance weights
    3. Refinement with residual connection
    
    Why it improves AUC: Better feature selection from each branch
    """
    def __init__(self, dim, num_branches=3, use_attention=True):
        super().__init__()
        self.num_branches = num_branches
        self.use_attention = use_attention
        
        # Learnable branch weights
        self.branch_weights = nn.Parameter(torch.ones(num_branches) / num_branches)
        
        if use_attention:
            self.branch_attention = ECAModule(dim)
        
        # Refinement operates on CONCATENATED features
        num_groups = min(32, dim)
        while dim % num_groups != 0:
            num_groups -= 1
        
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.GroupNorm(num_groups, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1)
        )
        
        # Residual scaling for stable training
        self.residual_scale = nn.Parameter(torch.ones(1) * 0.1)
    
    def forward(self, features_list):
        """
        Args:
            features_list: List of (B, H, W, C_i) tensors (different C_i)
        Returns:
            (B, H, W, C_total) where C_total = sum(C_i)
        """
        # Convert to (B, C, H, W) and concatenate
        features_2d = [f.permute(0, 3, 1, 2) for f in features_list]
        
        # Normalize weights
        weights = F.softmax(self.branch_weights, dim=0)
        
        # Weighted features (apply weights to individual branches)
        weighted_features = []
        for feat, w in zip(features_2d, weights):
            weighted_features.append(feat * w)
        
        fused = torch.cat(weighted_features, dim=1)  # (B, C_total, H, W)
        
        if self.use_attention:
            fused = self.branch_attention(fused)
        
        # Refine with residual
        identity = fused
        fused = self.refine(fused)
        fused = identity + self.residual_scale * fused
        
        return fused.permute(0, 2, 3, 1)  # (B, H, W, C_total)



if __name__ == "__main__":
    print("="*80)
    print("Testing FIXED ResidualFeatureFusion")
    print("="*80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Simulate 3-branch output with different dimensions
    hidden_dim = 96
    conv_dim = hidden_dim // 3  # 32
    pssm_dim = hidden_dim // 3  # 32
    gated_dim = hidden_dim - conv_dim - pssm_dim  # 32
    
    B, H, W = 2, 56, 56
    
    conv_out = torch.randn(B, H, W, conv_dim).to(device)
    pssm_out = torch.randn(B, H, W, pssm_dim).to(device)
    gated_out = torch.randn(B, H, W, gated_dim).to(device)
    
    print(f"Conv output: {conv_out.shape}")
    print(f"PSSM output: {pssm_out.shape}")
    print(f"Gated output: {gated_out.shape}")
    
    # Test fusion
    fusion = ResidualFeatureFusion(hidden_dim, num_branches=3).to(device)
    
    try:
        output = fusion([conv_out, pssm_out, gated_out])
        print(f"✓ Fusion output: {output.shape}")
        print(f"✓ Expected: ({B}, {H}, {W}, {hidden_dim})")
        
        assert output.shape == (B, H, W, hidden_dim), "Shape mismatch!"
        print("✓ All tests passed!")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("="*80)