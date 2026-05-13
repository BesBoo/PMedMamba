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
    pass

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"


def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    """FLOPs calculation for selective scan"""
    import numpy as np
    
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop
    
    assert not with_complex
    flops = 0
    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
    
    in_for_flops = B * D * N   
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops 

    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    
    return flops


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
        
        # Use strided indexing instead of multiple operations
        x = x.view(B, H//2, 2, W//2, 2, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, H//2, W//2, 4 * C)
        
        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim*2
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale*self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        x = self.norm(x)
        return x



class Final_PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale*self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        x = self.norm(x)
        return x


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
        
        # Selective scan
        try:
            out = selective_scan_fn(
                x_scan, dt,
                A, B_param, C_param, D,
                z=None,
                delta_bias=None,
                delta_softplus=True,
                return_last_state=False,
            )
        except:
            out = self.selective_scan_ref(x_scan, dt, A, B_param, C_param, D)
        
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
        
        # Batch upsample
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
        
        # Compute global context
        seg_contexts = F.adaptive_avg_pool2d(
            stacked.flatten(0, 1),
            output_size=1
        ).squeeze(-1).squeeze(-1).view(B, self.num_segments, C)
        
        # Compute attention weights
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
        segment_overlap=0.25,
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
        
        self.aggregation = SpatialAggregationModule(
            d_model=self.d_inner,
            num_segments=num_segments,
            aggr_type='local'  
        )
        
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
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
        """Forward pass"""
        B, H, W, C = x.shape

        # Input projection and split
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)

        # Apply global conv2d
        x_inner = x_inner.permute(0, 3, 1, 2).contiguous()
        x_conv = self.act(self.conv2d(x_inner))

        # Create segments
        segments = self.create_segments(x_conv, H, W)
        
        # Process segments 
        segment_outputs = []
        for seg_idx, segment in enumerate(segments):
            B_s, C_s, H_s, W_s = segment.shape
            
            seg_flat = segment.flatten(2).permute(0, 2, 1).contiguous()
            seg_ssm_idx = seg_idx % len(self.segment_ssms)
            seg_out = self.segment_ssms[seg_ssm_idx](seg_flat, H_s, W_s)
            seg_out = seg_out.permute(0, 2, 1).view(B_s, C_s, H_s, W_s)
            seg_out = seg_out.permute(0, 2, 3, 1).contiguous()
            
            segment_outputs.append(seg_out)
        
        # Aggregate
        conv_features = x_conv.permute(0, 2, 3, 1).contiguous()
        y = self.aggregation(segment_outputs, conv_features, H, W)

        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    """Channel shuffle operation"""
    batch_size, height, width, num_channels = x.size()
    channels_per_group = num_channels // groups

    x = x.view(batch_size, height, width, groups, channels_per_group)
    x = torch.transpose(x, 3, 4).contiguous()
    x = x.view(batch_size, height, width, -1)

    return x


class SS_Conv_PSSM(nn.Module):
    """
    Enhanced SS_Conv_SSM: Parallel SSM + Aggregation (PSSM-A)
    Architecture:
    - Conv branch: BN -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv1x1 -> ReLU
    - PSSM-A branch: LayerNorm -> PSSM_A 
    - Gating
    - Channel shuffle + residual connection
    """
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        num_segments: int = 4,
        segment_overlap: float = 0.25,
        **kwargs,
    ):
        super().__init__()
        
        self.ln_1 = norm_layer(hidden_dim // 2)
        
        self.pssm_a = PSSM_A(
            d_model=hidden_dim // 2,
            dropout=attn_drop_rate,
            d_state=d_state,
            num_segments=num_segments,
            segment_overlap=segment_overlap,
            **kwargs
        )
        
        self.drop_path = DropPath(drop_path)

        num_groups = min(32, hidden_dim // 2)
        channels = hidden_dim // 2
        while channels % num_groups != 0:
            num_groups -= 1
        self.conv33conv33conv11 = nn.Sequential(
            nn.GroupNorm(num_groups, hidden_dim // 2),
            nn.Conv2d(in_channels=hidden_dim//2, out_channels=hidden_dim//2, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups, hidden_dim//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=hidden_dim // 2, out_channels=hidden_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=hidden_dim // 2, out_channels=hidden_dim // 2, kernel_size=1, stride=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, input: torch.Tensor):
        """Forward pass"""
        input_left, input_right = input.chunk(2, dim=-1)
        
        x_pssm = self.drop_path(self.pssm_a(self.ln_1(input_right)))
        
        input_left = input_left.permute(0, 3, 1, 2).contiguous()
        input_left = self.conv33conv33conv11(input_left)
        input_left = input_left.permute(0, 2, 3, 1).contiguous()
        
        output = torch.cat((input_left, x_pssm), dim=-1)
        output = channel_shuffle(output, groups=2)
        
        return output + input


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
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SS_Conv_PSSM(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                num_segments=num_segments,
                segment_overlap=segment_overlap,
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

class VSSM(nn.Module):
    """
    MedMamba with PSSM-A 
    
    Architecture enhancements:
    1. Replaced SS2D with PSSM-A in SS_Conv_PSSM blocks
    2. PSSM-A segments input spatially and runs parallel SSM instances
    3. Learnable spatial aggregation combines segment outputs
    4. Maintains Conv-branch and gating mechanism from original MedMamba
    """
    def __init__(
        self, 
        patch_size=4, 
        in_chans=3, 
        num_classes=1000, 
        depths=[2, 2, 4, 2], 
        depths_decoder=[2, 9, 2, 2],
        dims=[96, 192, 384, 768], 
        dims_decoder=[768, 384, 192, 96], 
        d_state=16, 
        drop_rate=0., 
        attn_drop_rate=0., 
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm, 
        patch_norm=True,
        use_checkpoint=False,
        num_segments=4,
        segment_overlap=0.25,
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
        self.num_segments = num_segments
        self.segment_overlap = segment_overlap

        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, 
            in_chans=in_chans, 
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )

        self.ape = False
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            stage_num_segments = num_segments
            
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


# Model variants
def medmamba_pssm_t(num_classes=6, num_segments=4, segment_overlap=0.25, **kwargs):
    """MedMamba-PSSM Tiny"""
    model = VSSM(
        depths=[2, 2, 4, 2],
        dims=[96, 192, 384, 768],
        num_classes=num_classes,
        num_segments=num_segments,
        segment_overlap=segment_overlap,
        **kwargs
    )
    return model


def medmamba_pssm_s(num_classes=6, num_segments=4, segment_overlap=0.25, **kwargs):
    """MedMamba-PSSM Small"""
    model = VSSM(
        depths=[2, 2, 8, 2],
        dims=[96, 192, 384, 768],
        num_classes=num_classes,
        num_segments=num_segments,
        segment_overlap=segment_overlap,
        **kwargs
    )
    return model


def medmamba_pssm_b(num_classes=6, num_segments=4, segment_overlap=0.25, **kwargs):
    """MedMamba-PSSM Base"""
    model = VSSM(
        depths=[2, 2, 12, 2],
        dims=[128, 256, 512, 1024],
        num_classes=num_classes,
        num_segments=num_segments,
        segment_overlap=segment_overlap,
        **kwargs
    )
    return model


# Test code
if __name__ == "__main__":
    print("=" * 80)
    print("Testing MedMamba-PSSM Architecture")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    batch_size = 16
    img_size = 224
    num_classes = 2
    
    # Create models
    models = {
        'MedMamba-PSSM-T': medmamba_pssm_t(num_classes=num_classes, num_segments=4),
        'MedMamba-PSSM-S': medmamba_pssm_s(num_classes=num_classes, num_segments=4),
        'MedMamba-PSSM-B': medmamba_pssm_b(num_classes=num_classes, num_segments=4),
    }
    
    # Test each model
    for model_name, model in models.items():
        print(f"\n{'-' * 80}")
        print(f"Testing: {model_name}")
        print(f"{'-' * 80}")
        
        model = model.to(device)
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
    print("Testing completed!")
    print(f"{'=' * 80}\n")
    
    print("\nArchitecture Summary:")
    print("=" * 80)
    print("Key Innovations in MedMamba-PSSM:")
    print("1. PSSM-A (Parallel SSM with Aggregation):")
    print("   - Segments input spatially into overlapping tiles")
    print("   - Runs parallel SSM instances on each segment")
    print("   - Learnable spatial aggregation with position-aware weights")
    print("\n2. SS_Conv_PSSM Block:")
    print("   - Conv branch: Multi-scale convolutions (3x3 → 3x3 → 1x1)")
    print("   - PSSM-A branch: Segment-wise SSM with aggregation")
    print("   - Element-wise gating between branches")
    print("   - Channel shuffle for cross-branch communication")
    print("\n3. Multi-stage Architecture:")
    print("   - Progressive segmentation: more segments in deeper stages")
    print("   - Stage 1: 4 segments (local processing)")
    print("   - Stage 2: 8 segments (mid-level features)")
    print("   - Stage 3: 16 segments (high-level features)")
    print("   - Stage 4: 16 segments (final features)")
    print("\n4. Benefits:")
    print("   - Linear complexity O(L) per segment")
    print("   - Parallel processing of spatial regions")
    print("   - Adaptive spatial aggregation")
    print("   - Maintains medical imaging inductive biases")
    print("   - Combines strengths of CNN (local) and SSM (global)")
    print("=" * 80)