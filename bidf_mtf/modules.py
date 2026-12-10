"""Transformer layers shared between the forward generation flow and the
reverse understanding flow.

* ``GraphTransformerLayer`` (thesis GraphTransformer):
  - forward generation flow: IEG self-attention + FFN, the decoder-encoder
    cross sublayer is bypassed (eq. 4-19 .. 4-21).
  - reverse understanding flow: IEG self-attention + cross-attention to the
    prefix TextTransformer features + FFN (eq. 4-30 .. 4-33).

* ``TextTransformerLayer`` (thesis TextTransformer):
  - forward generation flow (decoder): causal self-attention + cross-attention
    to graph encoding + FFN (eq. 4-25 .. 4-27).
  - reverse understanding flow (encoder): causal self-attention + FFN, the
    cross sublayer is bypassed (eq. 4-29).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention, MultiSpaceIEGAttention
from .config import ModelConfig


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(torch.relu(self.w1(x))))


class GraphTransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ieg = MultiSpaceIEGAttention(
            d_model=cfg.d_model,
            n_heads_i=cfg.n_heads_i,
            n_heads_e=cfg.n_heads_e,
            n_heads_g=cfg.n_heads_g,
            n_relations=cfg.n_relations,
            dropout=cfg.dropout,
        )
        self.cross = MultiHeadAttention(cfg.d_model, cfg.n_text_heads, cfg.dropout)
        self.norm_self = nn.LayerNorm(cfg.d_model)
        self.norm_cross = nn.LayerNorm(cfg.d_model)
        self.norm_ff = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        g: torch.Tensor,
        internal_mask: torch.Tensor,
        external_mask: torch.Tensor,
        graph_mask: torch.Tensor,
        edge_rel: torch.Tensor,
        cross_kv: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.ieg(g, internal_mask, external_mask, graph_mask, edge_rel)
        g = self.norm_self(g + self.dropout(h))

        if cross_kv is not None:  # reverse flow: GraphDecoder cross to prefix text
            c = self.cross(g, cross_kv, cross_kv, kv_mask=cross_mask)
            g = self.norm_cross(g + self.dropout(c))

        g = self.norm_ff(g + self.dropout(self.ffn(g)))
        return g


class TextTransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_text_heads, cfg.dropout)
        self.cross = MultiHeadAttention(cfg.d_model, cfg.n_text_heads, cfg.dropout)
        self.norm_self = nn.LayerNorm(cfg.d_model)
        self.norm_cross = nn.LayerNorm(cfg.d_model)
        self.norm_ff = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        t: torch.Tensor,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        s = self.self_attn(t, t, t, causal=causal)
        t = self.norm_self(t + self.dropout(s))

        if memory is not None:  # forward decoder: cross to graph encoding
            c = self.cross(t, memory, memory, kv_mask=memory_mask)
            t = self.norm_cross(t + self.dropout(c))

        t = self.norm_ff(t + self.dropout(self.ffn(t)))
        return t
