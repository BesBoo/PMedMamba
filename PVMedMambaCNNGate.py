# PVMedMambaCNNGate.py
import time
import math
from functools import partial
from typing import Optional, Callable
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    selective_scan_fn = None
    selective_scan_ref = None

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    selective_scan_fn_v1 = None
    selective_scan_ref_v1 = None

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
try:
    from PVMedMambaV2_Improved import (
        MultiScaleSegmentSSM,
        CrossSegmentAttentionAggregation,
        EnhancedGatedCNNBlock,
        ResidualFeatureFusion
    )
    IMPROVED_COMPONENTS_AVAILABLE = True
    print("✓ Loaded improved components from PVMedMambaV2_Improved.py")
except ImportError as e:
    IMPROVED_COMPONENTS_AVAILABLE = False
    print(f"⚠ Warning: Could not import improved components: {e}")
    print("  Using original components instead")




class PatchEmbed2D(nn.Module):
    """Image to Patch Embedding"""
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    """Patch Merging Layer"""
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        x = x.view(B, H//2, 2, W//2, 2, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, H//2, W//2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    """Channel shuffle operation"""
    batch_size, height, width, num_channels = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, height, width, groups, channels_per_group)
    x = torch.transpose(x, 3, 4).contiguous()
    x = x.view(batch_size, height, width, -1)
    return x


# ============================================================================
# Gated CNN Module 
# ============================================================================

class GatedCNNBlock(nn.Module):
    """
    Gated CNN Block inspired by MambaOut
    
    Architecture:
    - Depthwise Conv (spatial mixing)
    - Channel mixing with gating
    - FFN with gating
    
    Key differences from standard Conv:
    - Uses gating mechanism for better information flow
    - Split channels for value and gate paths
    - Layer-wise gating control
    """
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        expansion_ratio: float = 2.0,
        drop_path: float = 0.,
        layer_scale_init_value: float = 1e-6,
        use_pos_emb: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        
        # Depthwise spatial mixing with gating
        self.dwconv = nn.Conv2d(
            dim, dim, 
            kernel_size=kernel_size, 
            padding=padding, 
            groups=dim
        )
        
        # Channel mixing projection
        self.channel_mix = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),  # Split into value and gate
        )
        
        # FFN with gating
        hidden_dim = int(dim * expansion_ratio)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim * 2),  # Split into value and gate
        )
        self.ffn_out = nn.Linear(hidden_dim, dim)
        
        # Layer scale for better training stability
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(dim), 
            requires_grad=True
        ) if layer_scale_init_value > 0 else None
        
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(dim), 
            requires_grad=True
        ) if layer_scale_init_value > 0 else None
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # Optional positional embedding
        self.use_pos_emb = use_pos_emb
        if use_pos_emb:
            self.pos_emb = nn.Parameter(torch.zeros(1, dim, 1, 1))
    
    def forward(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            (B, H, W, C)
        """
        input = x
        B, H, W, C = x.shape
        
        # Spatial mixing with depthwise conv
        x_spatial = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        if self.use_pos_emb:
            x_spatial = x_spatial + self.pos_emb
        
        x_spatial = self.dwconv(x_spatial)
        x_spatial = x_spatial.permute(0, 2, 3, 1)  # (B, H, W, C)
        
        # Channel mixing with gating
        channel_mixed = self.channel_mix(x_spatial)
        value, gate = channel_mixed.chunk(2, dim=-1)
        channel_out = value * F.silu(gate)
        
        if self.layer_scale_1 is not None:
            channel_out = self.layer_scale_1 * channel_out
        
        x = input + self.drop_path(channel_out)
        
        # FFN with gating
        ffn_input = x
        ffn_mixed = self.ffn(x)
        value, gate = ffn_mixed.chunk(2, dim=-1)
        ffn_out = self.ffn_out(value * F.silu(gate))
        
        if self.layer_scale_2 is not None:
            ffn_out = self.layer_scale_2 * ffn_out
        
        x = ffn_input + self.drop_path(ffn_out)
        
        return x


# ============================================================================
# PVMamba Components 
# ============================================================================

@torch.jit.script
def selective_scan_ref_jit(u, delta, A, B, C, D):
    """
    OPTIMIZED: JIT-compiled reference implementation of selective scan
    Used as fallback when selective_scan_fn is not available
    
    Args:
        u: (B, C, L)
        delta: (B, C, L)
        A: (C, N) - state transition
        B: (B, L, N) - input matrix
        C: (B, L, N) - output matrix
        D: (C,) - skip connection
    
    Returns:
        out: (B, C, L)
    """
    B_batch, C_dim, L = u.shape
    d_state = A.shape[1]
    
    u = u.float()
    delta = delta.float()
    delta = torch.nn.functional.softplus(delta)
    
    x = torch.zeros(B_batch, C_dim, d_state, device=u.device, dtype=torch.float32)
    ys = []
    
    deltaA = torch.exp(torch.einsum('bcl,cn->bcln', delta, A))
    deltaB_u = torch.einsum('bcl,bln,bcl->bcln', delta, B, u)
    
    for i in range(L):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        y = torch.einsum('bcn,bln->bc', x, C[:, i:i+1])
        ys.append(y)
    
    y = torch.stack(ys, dim=2)
    out = y + u * D.view(1, -1, 1)
    
    return out


class SegmentSSM(nn.Module):
    """SSM instance for a single segment"""
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.local_conv = nn.Conv2d(
            self.d_inner, 
            self.d_inner, 
            kernel_size=3, 
            padding=1, 
            groups=self.d_inner,
            bias=conv_bias,
            **factory_kwargs
        )
        num_groups = min(32, self.d_inner)
        while self.d_inner % num_groups != 0:
            num_groups -= 1
        self.local_norm = nn.GroupNorm(num_groups, self.d_inner)
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
        self.dt_proj = self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
        
        self.A_log = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=False, **factory_kwargs)
        self.D = self.D_init(self.d_inner, copies=1, merge=False, **factory_kwargs)

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True, **kwargs):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True, **kwargs):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward(self, x, H_seg, W_seg):
        """
        x: (B, L_seg, C) - segment tokens
        H_seg, W_seg: spatial dimensions of segment
        Returns: (B, L_seg, C)
        """
        B, L, C = x.shape
        
        x_2d = x.permute(0, 2, 1).contiguous().view(B, C, H_seg, W_seg)
        x_2d = self.local_conv(x_2d)
        x_2d = self.local_norm(x_2d)
        x_2d = self.act(x_2d)
        x = x_2d.flatten(2).permute(0, 2, 1).contiguous()
        
        x_dbl = self.x_proj(x)
        dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt)
        
        x_scan = x.permute(0, 2, 1).contiguous()
        dt = dt.permute(0, 2, 1).contiguous()
        B_param = B_param.contiguous()
        C_param = C_param.contiguous()
        
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        
        if selective_scan_fn is not None:
            try:
                out = selective_scan_fn(
                    x_scan, dt,
                    A, B_param, C_param, D,
                    z=None,
                    delta_bias=None,
                    delta_softplus=True,
                    return_last_state=False,
                )
            except Exception:
                # OPTIMIZED: Use JIT-compiled fallback
                out = selective_scan_ref_jit(x_scan, dt, A, B_param, C_param, D)
        else:
            # OPTIMIZED: Use JIT-compiled fallback
            out = selective_scan_ref_jit(x_scan, dt, A, B_param, C_param, D)
        
        out = out.permute(0, 2, 1).contiguous()
        return out

    def selective_scan_ref(self, u, delta, A, B, C, D):
        """Reference implementation of selective scan"""
        B_batch, C_dim, L = u.shape
        d_state = A.shape[1]
        
        u = u.float()
        delta = delta.float()
        delta = F.softplus(delta)
        
        x = torch.zeros(B_batch, C_dim, d_state, device=u.device, dtype=torch.float32)
        ys = []
        
        deltaA = torch.exp(torch.einsum('bcl,cn->bcln', delta, A))
        deltaB_u = torch.einsum('bcl,bln,bcl->bcln', delta, B, u)
        
        for i in range(L):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            y = torch.einsum('bcn,bln->bc', x, C[:, i:i+1])
            ys.append(y)
        
        y = torch.stack(ys, dim=2)
        out = y + u * D.view(1, -1, 1)
        
        return out


class SpatialAggregationModule(nn.Module):
    
    def __init__(self, d_model, num_segments, aggr_type='hybrid'):
        super().__init__()
        self.num_segments = num_segments
        self.aggr_type = aggr_type
        
        if aggr_type in ['local', 'hybrid']:
            self.local_pool = nn.Identity()  
        
        if aggr_type in ['adaptive', 'hybrid']:
            reduced_dim = max(d_model // 8, 32)
            self.query_proj = nn.Linear(d_model, reduced_dim)
            self.key_proj = nn.Linear(d_model, reduced_dim)
            self.value_proj = nn.Linear(d_model, d_model)
            self.segment_bias = nn.Parameter(torch.zeros(num_segments, 1, 1, 1))
        
        num_groups_refine = min(32, d_model)
        while d_model % num_groups_refine != 0:
            num_groups_refine -= 1
        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model),
            nn.GroupNorm(num_groups_refine, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, 1),
        )
        
        if aggr_type == 'hybrid':
            self.gate = nn.Parameter(torch.tensor(0.5))
    
    def local_aggregation(self, segment_outputs, H, W):
        """Local pooling-based aggregation"""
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
        
        stacked = torch.stack(upsampled, dim=1)
        pooled = stacked.mean(dim=1)
        
        return pooled
    
    def adaptive_aggregation(self, segment_outputs, H, W):
        """Content-aware aggregation"""
        B = segment_outputs[0].shape[0]
        C = segment_outputs[0].shape[3]
        
        upsampled = []
        for seg_idx, seg_out in enumerate(segment_outputs):
            if seg_out.shape[1] != H or seg_out.shape[2] != W:
                seg_up = F.interpolate(
                    seg_out.permute(0, 3, 1, 2),
                    size=(H, W),
                    mode='bilinear',
                    align_corners=False
                )
            else:
                seg_up = seg_out.permute(0, 3, 1, 2)
            
            seg_up = seg_up + self.segment_bias[seg_idx]
            upsampled.append(seg_up)
        
        stacked = torch.stack(upsampled, dim=1)
        
        seg_contexts = F.adaptive_avg_pool2d(
            stacked.flatten(0, 1),
            output_size=1
        ).squeeze(-1).squeeze(-1).view(B, self.num_segments, C)
        
        query = self.query_proj(seg_contexts.mean(dim=1, keepdim=True))
        key = self.key_proj(seg_contexts)
        
        attn_weights = torch.bmm(query, key.transpose(1, 2))
        attn_weights = F.softmax(attn_weights / (C ** 0.5), dim=-1)
        attn_weights = attn_weights.squeeze(1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        aggregated = (stacked * attn_weights).sum(dim=1)
        
        return aggregated
    
    def forward(self, segment_outputs, conv_features, H, W):
        """
        Args:
            segment_outputs: List of (B, H_seg, W_seg, C)
            conv_features: Not used
            H, W: Target spatial dimensions
        Returns:
            (B, H, W, C) aggregated features
        """
        if self.aggr_type == 'local':
            out = self.local_aggregation(segment_outputs, H, W)
        
        elif self.aggr_type == 'adaptive':
            out = self.adaptive_aggregation(segment_outputs, H, W)
        
        else:  # hybrid
            out_local = self.local_aggregation(segment_outputs, H, W)
            out_adaptive = self.adaptive_aggregation(segment_outputs, H, W)
            
            gate_sigmoid = torch.sigmoid(self.gate)
            out = gate_sigmoid * out_local + (1 - gate_sigmoid) * out_adaptive
        
        out = self.refine(out)
        out = out.permute(0, 2, 3, 1).contiguous()
        
        return out


class PSSM_A(nn.Module):
    """Parallel SSM with Aggregation (PSSM-A)"""
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        num_segments=4, 
        segment_overlap=0.4,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.num_segments = num_segments
        self.segment_overlap = segment_overlap
        
        self._segment_indices_cache = {}

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        if IMPROVED_COMPONENTS_AVAILABLE and MultiScaleSegmentSSM is not None:
            print("  ✓ Using MultiScaleSegmentSSM (improved)")
            self.segment_ssms = nn.ModuleList([
                MultiScaleSegmentSSM(
                    d_model=self.d_inner,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=1,
                    dt_rank=dt_rank,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_init=dt_init,
                    dt_scale=dt_scale,
                    dt_init_floor=dt_init_floor,
                    conv_bias=conv_bias,
                    bias=bias,
                    **factory_kwargs,
                )
                for _ in range(num_segments)
            ])
        else:
            print("  ⚠ Using original SegmentSSM")
            self.segment_ssms = nn.ModuleList([
                SegmentSSM(
                    d_model=self.d_inner,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=1,
                    dt_rank=dt_rank,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_init=dt_init,
                    dt_scale=dt_scale,
                    dt_init_floor=dt_init_floor,
                    conv_bias=conv_bias,
                    bias=bias,
                    **factory_kwargs,
                )
                for _ in range(num_segments)
            ])
        
        if IMPROVED_COMPONENTS_AVAILABLE and CrossSegmentAttentionAggregation is not None:
            print("  ✓ Using CrossSegmentAttentionAggregation (improved)")
            self.aggregation = CrossSegmentAttentionAggregation(
                d_model=self.d_inner,
                num_segments=num_segments,
                num_heads=8
            )
        else:
            print("  ⚠ Using original SpatialAggregationModule")
            self.aggregation = SpatialAggregationModule(
                d_model=self.d_inner,
                num_segments=num_segments,
                aggr_type='local'
            )
        
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    def _compute_segment_indices(self, H, W):
        """OPTIMIZATION: Compute segment indices once and cache"""
        num_seg_per_side = int(math.sqrt(self.num_segments))
        
        seg_h = H // num_seg_per_side
        seg_w = W // num_seg_per_side
        
        overlap_h = int(seg_h * self.segment_overlap)
        overlap_w = int(seg_w * self.segment_overlap)
        
        indices = []
        for i in range(num_seg_per_side):
            for j in range(num_seg_per_side):
                h_start = max(0, i * seg_h - overlap_h)
                h_end = min(H, (i + 1) * seg_h + overlap_h)
                w_start = max(0, j * seg_w - overlap_w)
                w_end = min(W, (j + 1) * seg_w + overlap_w)
                indices.append((h_start, h_end, w_start, w_end))
        
        return indices
    
    def create_segments(self, x, H, W):
        """OPTIMIZED: Use cached indices for faster segmentation"""
        cache_key = (H, W)
        
        # Get or compute indices
        if cache_key not in self._segment_indices_cache:
            self._segment_indices_cache[cache_key] = self._compute_segment_indices(H, W)
        
        indices = self._segment_indices_cache[cache_key]
        
        # Extract segments using cached indices
        segments = []
        for h_start, h_end, w_start, w_end in indices:
            segment = x[:, :, h_start:h_end, w_start:w_end]
            segments.append(segment)
        
        return segments

    def forward(self, x, **kwargs):
        """Forward pass"""
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)

        x_inner = x_inner.permute(0, 3, 1, 2).contiguous()
        x_conv = self.act(self.conv2d(x_inner))

        segments = self.create_segments(x_conv, H, W)
        
        segment_outputs = []
        for seg_idx, segment in enumerate(segments):
            B_s, C_s, H_s, W_s = segment.shape
            
            seg_flat = segment.flatten(2).permute(0, 2, 1).contiguous()
            seg_ssm_idx = seg_idx % len(self.segment_ssms)
            seg_out = self.segment_ssms[seg_ssm_idx](seg_flat, H_s, W_s)
            seg_out = seg_out.permute(0, 2, 1).view(B_s, C_s, H_s, W_s)
            seg_out = seg_out.permute(0, 2, 3, 1).contiguous()
            
            segment_outputs.append(seg_out)
        
        conv_features = x_conv.permute(0, 2, 3, 1).contiguous()
        y = self.aggregation(segment_outputs, conv_features, H, W)

        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out


# ============================================================================
# HYBRID BLOCK: MedMamba Conv + PVMamba + Gated CNN
# ============================================================================

class HybridBlock(nn.Module):
    """
    Hybrid Block combining:
    1. MedMamba Conv-branch (multi-scale convolutions)
    2. PVMamba PSSM-A (parallel SSM with aggregation)
    3. Gated CNN (MambaOut style)
    
    Architecture options:
    - three_way: Conv || PSSM-A || GatedCNN (3 parallel branches)
    - two_way_pssm_gated: PSSM-A || GatedCNN (2 branches, no conv)
    - two_way_conv_gated: Conv || GatedCNN (2 branches, no PSSM)
    - sequential: Conv -> PSSM-A -> GatedCNN (sequential)
    """
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        num_segments: int = 4,
        segment_overlap: float = 0.4,
        gated_kernel_size: int = 7,
        gated_expansion: float = 2.0,
        architecture: str = 'three_way',  # 'three_way', 'two_way_pssm_gated', 'two_way_conv_gated', 'sequential'
        **kwargs,
    ):
        super().__init__()
        
        self.architecture = architecture
        self.drop_path = DropPath(drop_path)
        
        if architecture == 'three_way':
            # Conv (1/4) || PSSM-A (1/2) || GatedCNN (1/4)
            self.conv_dim = hidden_dim // 4
            self.pssm_dim = hidden_dim // 2
            self.gated_dim = hidden_dim - self.conv_dim - self.pssm_dim  # Remainder
            
            # Conv branch (MedMamba style)
            num_groups = min(32, self.conv_dim)
            while self.conv_dim % num_groups != 0:
                num_groups -= 1
            
            self.ln_conv = nn.GroupNorm(num_groups, self.conv_dim)
            self.conv_branch = nn.Sequential(
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, self.conv_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, self.conv_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=1, stride=1),
                nn.ReLU(inplace=True)
            )
            
            # PSSM-A branch
            self.ln_pssm = norm_layer(self.pssm_dim)
            self.pssm_branch = PSSM_A(
                d_model=self.pssm_dim,
                dropout=attn_drop_rate,
                d_state=d_state,
                num_segments=num_segments,
                segment_overlap=segment_overlap,
                **kwargs
            )
            
            # Gated CNN branch
            if IMPROVED_COMPONENTS_AVAILABLE and EnhancedGatedCNNBlock is not None:
                print("  ✓ Using EnhancedGatedCNNBlock (improved)")
                self.gated_branch = EnhancedGatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            else:
                print("  ⚠ Using original GatedCNNBlock")
                self.gated_branch = GatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            
            num_groups_final = 3

            if IMPROVED_COMPONENTS_AVAILABLE and ResidualFeatureFusion is not None:
                print("  ✓ Using ResidualFeatureFusion (improved)")
                self.fusion = ResidualFeatureFusion(hidden_dim, num_branches=3)
            else:
                print("  ⚠ Using channel_shuffle")
                self.fusion = None
            
        elif architecture == 'two_way_pssm_gated':
            # 2 branches: PSSM-A (1/2) || GatedCNN (1/2)
            self.pssm_dim = hidden_dim // 2
            self.gated_dim = hidden_dim - self.pssm_dim
            
            self.ln_pssm = norm_layer(self.pssm_dim)
            self.pssm_branch = PSSM_A(
                d_model=self.pssm_dim,
                dropout=attn_drop_rate,
                d_state=d_state,
                num_segments=num_segments,
                segment_overlap=segment_overlap,
                **kwargs
            )
            
            if IMPROVED_COMPONENTS_AVAILABLE and EnhancedGatedCNNBlock is not None:
                print("  ✓ Using EnhancedGatedCNNBlock (improved)")
                self.gated_branch = EnhancedGatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            else:
                print("  ⚠ Using original GatedCNNBlock")
                self.gated_branch = GatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            
            num_groups_final = 2
            
            if IMPROVED_COMPONENTS_AVAILABLE and ResidualFeatureFusion is not None:
                print("  ✓ Using ResidualFeatureFusion (improved)")
                self.fusion = ResidualFeatureFusion(hidden_dim, num_branches=2)
            else:
                print("  ⚠ Using channel_shuffle")
                self.fusion = None
            
            num_groups_final = 2
            
        elif architecture == 'two_way_conv_gated':
            # 2 branches: Conv (1/2) || GatedCNN (1/2)
            self.conv_dim = hidden_dim // 2
            self.gated_dim = hidden_dim - self.conv_dim
            
            num_groups = min(32, self.conv_dim)
            while self.conv_dim % num_groups != 0:
                num_groups -= 1
            
            self.ln_conv = nn.GroupNorm(num_groups, self.conv_dim)
            self.conv_branch = nn.Sequential(
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, self.conv_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, self.conv_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.conv_dim, self.conv_dim, kernel_size=1, stride=1),
                nn.ReLU(inplace=True)
            )
            
            if IMPROVED_COMPONENTS_AVAILABLE and EnhancedGatedCNNBlock is not None:
                print("  ✓ Using EnhancedGatedCNNBlock (improved)")
                self.gated_branch = EnhancedGatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            else:
                print("  ⚠ Using original GatedCNNBlock")
                self.gated_branch = GatedCNNBlock(
                    dim=self.gated_dim,
                    kernel_size=gated_kernel_size,
                    expansion_ratio=gated_expansion,
                    drop_path=0.,
                )
            
            num_groups_final = 2
            
            if IMPROVED_COMPONENTS_AVAILABLE and ResidualFeatureFusion is not None:
                print("  ✓ Using ResidualFeatureFusion (improved)")
                self.fusion = ResidualFeatureFusion(hidden_dim, num_branches=2)
            else:
                print("  ⚠ Using channel_shuffle")
                self.fusion = None
            
        elif architecture == 'sequential':
            num_groups = min(32, hidden_dim)
            while hidden_dim % num_groups != 0:
                num_groups -= 1
            
            self.ln_conv = nn.GroupNorm(num_groups, hidden_dim)
            self.conv_branch = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, stride=1),
                nn.ReLU(inplace=True)
            )
            
            self.ln_pssm = norm_layer(hidden_dim)
            self.pssm_branch = PSSM_A(
                d_model=hidden_dim,
                dropout=attn_drop_rate,
                d_state=d_state,
                num_segments=num_segments,
                segment_overlap=segment_overlap,
                **kwargs
            )
            
            self.gated_branch = GatedCNNBlock(
                dim=hidden_dim,
                kernel_size=gated_kernel_size,
                expansion_ratio=gated_expansion,
                drop_path=0.,
            )
            
            num_groups_final = 1

    def forward(self, input: torch.Tensor):
        """
        Args:
            input: (B, H, W, C)
        Returns:
            (B, H, W, C)
        """
        
        if self.architecture == 'three_way':
            # Split into 3 branches
            conv_input, pssm_input, gated_input = torch.split(
                input, 
                [self.conv_dim, self.pssm_dim, self.gated_dim], 
                dim=-1
            )
            
            # Conv branch
            conv_input_2d = conv_input.permute(0, 3, 1, 2).contiguous()
            conv_input_2d = self.ln_conv(conv_input_2d)
            conv_out = self.conv_branch(conv_input_2d)
            conv_out = conv_out.permute(0, 2, 3, 1).contiguous()
            
            # PSSM-A branch
            pssm_out = self.drop_path(self.pssm_branch(self.ln_pssm(pssm_input)))
            
            # Gated CNN branch
            gated_out = self.gated_branch(gated_input)
            

            if hasattr(self, 'fusion') and self.fusion is not None:
                # Use improved ResidualFeatureFusion
                output = self.fusion([conv_out, pssm_out, gated_out])
            else:
                # Fallback to channel_shuffle
                output = torch.cat([conv_out, pssm_out, gated_out], dim=-1)
                output = channel_shuffle(output, groups=3)
            
            return output + input
            
        elif self.architecture == 'two_way_pssm_gated':
            # Split into 2 branches: PSSM-A || GatedCNN
            pssm_input, gated_input = torch.split(
                input, 
                [self.pssm_dim, self.gated_dim], 
                dim=-1
            )
            
            pssm_out = self.drop_path(self.pssm_branch(self.ln_pssm(pssm_input)))
            gated_out = self.gated_branch(gated_input)
            
            if hasattr(self, 'fusion') and self.fusion is not None:
                output = self.fusion([pssm_out, gated_out])
            else:
                output = torch.cat([pssm_out, gated_out], dim=-1)
                output = channel_shuffle(output, groups=2)
            
            return output + input
            
        elif self.architecture == 'two_way_conv_gated':
            # Split into 2 branches: Conv || GatedCNN
            conv_input, gated_input = torch.split(
                input, 
                [self.conv_dim, self.gated_dim], 
                dim=-1
            )
            
            conv_input_2d = conv_input.permute(0, 3, 1, 2).contiguous()
            conv_input_2d = self.ln_conv(conv_input_2d)
            conv_out = self.conv_branch(conv_input_2d)
            conv_out = conv_out.permute(0, 2, 3, 1).contiguous()
            
            gated_out = self.gated_branch(gated_input)
            
            if hasattr(self, 'fusion') and self.fusion is not None:
                output = self.fusion([conv_out, gated_out])
            else:
                output = torch.cat([conv_out, gated_out], dim=-1)
                output = channel_shuffle(output, groups=2)
            
            return output + input
            
        else:  # sequential
            # Conv -> PSSM-A -> GatedCNN
            x = input
            
            # Conv branch
            x_2d = x.permute(0, 3, 1, 2).contiguous()
            x_2d = self.ln_conv(x_2d)
            x_conv = self.conv_branch(x_2d)
            x = x_conv.permute(0, 2, 3, 1).contiguous() + x
            
            # PSSM-A branch
            x = x + self.drop_path(self.pssm_branch(self.ln_pssm(x)))
            
            # Gated CNN branch
            x = self.gated_branch(x)
            
            return x


# ============================================================================
# VSSM Layer with Hybrid Blocks
# ============================================================================

class VSSLayer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        d_state,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        num_segments=4,
        segment_overlap=0.25,
        gated_kernel_size=7,
        gated_expansion=2.0,
        architecture='three_way',
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            HybridBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                num_segments=num_segments,
                segment_overlap=segment_overlap,
                gated_kernel_size=gated_kernel_size,
                gated_expansion=gated_expansion,
                architecture=architecture,
            )
            for i in range(depth)
        ])

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        if self.downsample is not None:
            x = self.downsample(x)

        return x


# ============================================================================
# Main Model: VSSM with Hybrid Architecture
# ============================================================================

class VSSM_Hybrid(nn.Module):
    """
    Hybrid VSSM: MedMamba + PVMamba + Gated CNN
    
    Key Features:
    1. MedMamba Conv-branch: Multi-scale convolutions for local features
    2. PVMamba PSSM-A: Parallel SSM with spatial aggregation
    3. Gated CNN (MambaOut): Strong gating mechanisms
    4. Flexible architecture: 3-way parallel, 2-way parallel, or sequential
    """
    def __init__(
        self, 
        patch_size=4, 
        in_chans=3, 
        num_classes=1000, 
        depths=[2, 2, 4, 2], 
        dims=[96, 192, 384, 768], 
        d_state=16, 
        drop_rate=0., 
        attn_drop_rate=0., 
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm, 
        patch_norm=True,
        use_checkpoint=False,
        num_segments=4,
        segment_overlap=0.4,
        gated_kernel_size=7,
        gated_expansion=2.0,
        architecture='three_way',  # Architecture type for hybrid blocks
        **kwargs
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims
        self.architecture = architecture

        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, 
            in_chans=in_chans, 
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )

        self.ape = False
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            stage_num_segments = num_segments * (2 ** min(i_layer, 2))  # Progressive segments
            
            layer = VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate, 
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                num_segments=stage_num_segments,
                segment_overlap=segment_overlap,
                gated_kernel_size=gated_kernel_size,
                gated_expansion=gated_expansion,
                architecture=architecture,
            )
            self.layers.append(layer)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _init_weights(self, m: nn.Module):
        """Initialize weights"""
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_backbone(self, x):
        """Forward pass through encoder backbone"""
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)
        return x

    def forward(self, x):
        """Forward pass for classification"""
        x = self.forward_backbone(x)
        x = x.permute(0, 3, 1, 2)
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.head(x)
        return x


# ============================================================================
# Model Variants
# ============================================================================

def hybrid_vssm_t(num_classes=6, architecture='three_way', **kwargs):
    """Hybrid VSSM Tiny"""
    # IMPROVED: Set better defaults
    kwargs.setdefault('segment_overlap', 0.4)
    kwargs.setdefault('num_segments', 4)
    
    model = VSSM_Hybrid(
        depths=[2, 2, 4, 2],
        dims=[96, 192, 384, 768],
        num_classes=num_classes,
        architecture=architecture,
        **kwargs
    )
    return model


def hybrid_vssm_s(num_classes=6, architecture='three_way', **kwargs):
    """Hybrid VSSM Small"""
    model = VSSM_Hybrid(
        depths=[2, 2, 8, 2],
        dims=[96, 192, 384, 768],
        num_classes=num_classes,
        architecture=architecture,
        **kwargs
    )
    return model


def hybrid_vssm_b(num_classes=6, architecture='three_way', **kwargs):
    """Hybrid VSSM Base"""
    model = VSSM_Hybrid(
        depths=[2, 2, 12, 2],
        dims=[128, 256, 512, 1024],
        num_classes=num_classes,
        architecture=architecture,
        **kwargs
    )
    return model


if __name__ == "__main__":
    print("=" * 80)
    print("Testing Hybrid VSSM: MedMamba + PVMamba + Gated CNN")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    batch_size = 4
    img_size = 224
    num_classes = 2
    
    architectures = ['three_way', 'two_way_pssm_gated', 'two_way_conv_gated', 'sequential']
    
    for arch in architectures:
        print(f"\n{'=' * 80}")
        print(f"Testing Architecture: {arch.upper()}")
        print(f"{'=' * 80}")
        
        model = hybrid_vssm_t(
            num_classes=num_classes,
            num_segments=4,
            segment_overlap=0.25,
            gated_kernel_size=7,
            gated_expansion=2.0,
            architecture=arch
        ).to(device)
        
        model.eval()
        
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {n_parameters / 1e6:.2f}M")
        
        with torch.no_grad():
            x = torch.randn(batch_size, 3, img_size, img_size).to(device)
            print(f"Input shape: {x.shape}")
            
            try:
                output = model(x)
                print(f"Output shape: {output.shape}")
                print(f"✓ Forward pass successful!")
                
                model.train()
                output = model(x)
                loss = output.sum()
                loss.backward()
                print(f"✓ Backward pass successful!")
                
            except Exception as e:
                print(f"✗ Error: {e}")
                import traceback
                traceback.print_exc()
        
        del model
        torch.cuda.empty_cache()
    
    print(f"\n{'=' * 80}")
    print("Architecture Summary")
    print(f"{'=' * 80}")
    print("\n1. THREE_WAY (Conv || PSSM-A || GatedCNN):")
    print("   - 3 parallel branches processing different channel subsets")
    print("   - Conv: 1/3 channels, PSSM-A: 1/3 channels, GatedCNN: 1/3 channels")
    print("   - Channel shuffle for cross-branch communication")
    print("   - Best for: Maximum diversity in feature extraction")
    
    print("\n2. TWO_WAY_PSSM_GATED (PSSM-A || GatedCNN):")
    print("   - 2 parallel branches: SSM-based and CNN-based")
    print("   - PSSM-A: 1/2 channels, GatedCNN: 1/2 channels")
    print("   - Focuses on long-range (SSM) and gated local (CNN)")
    print("   - Best for: Balance between SSM and CNN strengths")
    
    print("\n3. TWO_WAY_CONV_GATED (Conv || GatedCNN):")
    print("   - 2 parallel branches: both CNN-based")
    print("   - Conv: 1/2 channels, GatedCNN: 1/2 channels")
    print("   - Traditional conv + gated conv")
    print("   - Best for: Pure CNN approach with gating")
    
    print("\n4. SEQUENTIAL (Conv -> PSSM-A -> GatedCNN):")
    print("   - Sequential processing of full feature map")
    print("   - Each branch processes entire hidden_dim")
    print("   - Deep feature transformation pipeline")
    print("   - Best for: Hierarchical feature extraction")
    
    print("\nKey Innovations:")
    print("- Gated CNN (MambaOut style): Strong gating for information flow")
    print("- PSSM-A: Parallel SSM with spatial aggregation")
    print("- MedMamba Conv: Multi-scale convolutions")
    print("- Flexible architecture: Choose best for your task")
    print("=" * 80)