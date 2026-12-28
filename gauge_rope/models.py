"""2-layer pre-norm causal Transformer with automatic exact parameter matching across all 6 arms."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .layers import CausalGaugeAttentionArm


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GaugeTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalGaugeAttentionArm(
            d_model=d_model, n_heads=n_heads, arm=arm, rope_base=rope_base
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        attn_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, diag


VALID_MODEL_ARMS = CausalGaugeAttentionArm.VALID_ARMS + (
    "gdn_attn_layer_hybrid",
    "gdn_nope_layer_hybrid",
    "deltaproduct2_nope_layer_hybrid",
)


def resolve_layer_arm(arm: str, layer_idx: int) -> str:
    """Resolve per-layer attention arm (supports layer-interleaved hybrids)."""
    if arm == "gdn_attn_layer_hybrid":
        # 1:1 layer-interleaved hybrid: L0 = ShortConv4 GDN (state tracking), L1 = Standard RoPE Softmax (KV lookup)
        return "gated_deltanet" if (layer_idx % 2 == 0) else "standard_rope"
    if arm == "gdn_nope_layer_hybrid":
        # 1:1 layer-interleaved NoPE hybrid (Qwen3-Next/Jamba-style): L0 = ShortConv4 GDN, L1 = Pure NoPE Softmax
        return "gated_deltanet" if (layer_idx % 2 == 0) else "standard_nope"
    if arm == "deltaproduct2_nope_layer_hybrid":
        # 1:1 layer-interleaved 2-reflection DeltaProduct + NoPE hybrid: L0 = DeltaProduct(n_h=2), L1 = Pure NoPE
        return "deltaproduct2" if (layer_idx % 2 == 0) else "standard_nope"
    return arm


def compute_matched_dff(
    d_model: int,
    n_heads: int,
    arm: str,
    base_d_ff: int = 160,
    rope_base: float = 500.0,
    n_layers: int = 2,
) -> int:
    """Compute MLP hidden width d_ff so `arm` matches `standard_rope` parameters within <= 2*d_model."""
    if arm == "standard_rope":
        return base_d_ff
    p_base = sum(
        p.numel() for p in CausalGaugeAttentionArm(d_model, n_heads, "standard_rope", rope_base).parameters()
    )
    total_delta = 0
    for li in range(n_layers):
        l_arm = resolve_layer_arm(arm, li)
        p_arm = sum(
            p.numel() for p in CausalGaugeAttentionArm(d_model, n_heads, l_arm, rope_base).parameters()
        )
        total_delta += p_arm - p_base
    # 2-layer MLP per block has 2 * d_model * d_ff params across n_layers
    dff = round(base_d_ff - total_delta / float(n_layers * 2 * d_model))
    return max(32, int(dff))


class GaugeCausalTransformer(nn.Module):
    """Parameter-matched 2-layer causal Transformer for Paper 2A falsification experiments."""

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        arm: str,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        base_d_ff: int = 160,
        d_ff: Optional[int] = None,
        param_match: bool = True,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = (
                compute_matched_dff(
                    d_model, n_heads, arm, base_d_ff=base_d_ff, rope_base=rope_base, n_layers=n_layers
                )
                if param_match
                else base_d_ff
            )
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.arm = arm
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=1.0 / (d_model ** 0.5))

        self.blocks = nn.ModuleList(
            [
                GaugeTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    arm=resolve_layer_arm(arm, li),
                    rope_base=rope_base,
                )
                for li in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, bias=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        query_positions: Optional[torch.Tensor] = None,
        return_all_positions: bool = False,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)

        if return_all_positions:
            return self.head(self.final_norm(x)), diags
        if query_positions is None:
            return self.head(self.final_norm(x[:, -1, :])), diags
        if query_positions.dim() == 1:
            x_sel = self.final_norm(x[:, query_positions, :])
        else:
            gather_idx = query_positions.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            x_sel = self.final_norm(torch.gather(x, dim=1, index=gather_idx))
        return self.head(x_sel), diags
