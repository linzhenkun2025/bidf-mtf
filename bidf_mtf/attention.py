"""Multi-head attention modules: generic MHA and the three-space IEG module.

The IEG module (thesis eqs. 4-7 .. 4-14) computes three masked self-attention
branches on the same node set:
  * Internal I  : restricted to words of the same entity/title span;
  * External E  : fully connected over valid nodes;
  * Graph G     : GAT-style attention over first-order graph neighbours, with a
                  relation-conditioned transform and an inverse relation.
The three branch outputs are concatenated and projected back to d_model.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(length: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))


def sinusoidal_pe(max_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, device=device)
    position = torch.arange(max_len, dtype=torch.float, device=device).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float, device=device)
        * -(math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe


class MultiHeadAttention(nn.Module):
    """Standard scaled dot-product MHA (text self-attention and cross-attention)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        B, Lq, _ = q.shape
        Lk = k.shape[1]
        qh = self._split(self.q_proj(q))
        kh = self._split(self.k_proj(k))
        vh = self._split(self.v_proj(v))

        scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(self.d_k)

        if causal:
            cm = causal_mask(Lq, q.device)
            scores = scores.masked_fill(~cm.unsqueeze(0).unsqueeze(0), -1e9)
        if kv_mask is not None:
            scores = scores.masked_fill(
                ~kv_mask[:, None, None, :], -1e9
            )
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        ctx = torch.matmul(attn, vh)
        ctx = ctx.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.out_proj(ctx)


class _Branch(nn.Module):
    """One masked dot-product attention branch used inside IEG."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        space_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        qh = self.q_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        kh = self.k_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        vh = self.v_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(~space_mask[:, None, :, :], -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, vh)
        return ctx.transpose(1, 2).contiguous().view(B, N, self.n_heads * self.d_k)


class GraphBranch(nn.Module):
    """GAT-style graph branch with relation-conditioned messages.

    Deviation from the thesis: the original uses a full per-relation matrix W_r.
    Here it is simplified to a shared value transform and a per-relation
    attention bias; the weighted q*k score is not the thesis's concatenation
    GAT score (see DEVIATIONS.md).
    """

    def __init__(self, d_model: int, n_heads: int, n_relations: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_relations = n_relations
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        # 2 * n_relations: forward + inverse relation slots; -1 = no edge.
        # Relation conditioning enters through an attention bias. The per-relation
        # value matrix W_r from the thesis is approximated by the shared V transform
        # (see DEVIATIONS.md).
        self.rel_bias = nn.Embedding(2 * n_relations + 1, n_heads, padding_idx=2 * n_relations)
        self.attn_vec = nn.Parameter(torch.zeros(1, n_heads, self.d_k))
        nn.init.xavier_uniform_(self.attn_vec)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(
        self,
        x: torch.Tensor,
        graph_mask: torch.Tensor,
        edge_rel: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        qh = self.q_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        kh = self.k_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        vh = self.v_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Simplified weighted bilinear q*k score plus relation bias (not exact GAT).
        qk = qh.unsqueeze(3) * kh.unsqueeze(2)  # B,H,N,N,d_k
        av = self.attn_vec.view(1, self.n_heads, 1, 1, self.d_k)
        score = (qk * av).sum(-1) / math.sqrt(self.d_k)
        pad_slot = 2 * self.n_relations
        rel_idx = edge_rel.clone()
        rel_idx[rel_idx < 0] = pad_slot
        score = score + self.rel_bias(rel_idx).permute(0, 3, 1, 2)
        score = self.leaky(score)
        score = score.masked_fill(~graph_mask[:, None, :, :], -1e9)
        attn = F.softmax(score, dim=-1)

        ctx = torch.matmul(attn, vh)
        return ctx.transpose(1, 2).contiguous().view(B, N, self.n_heads * self.d_k)


class MultiSpaceIEGAttention(nn.Module):
    """Concat [MultiHead_I; MultiHead_E; MultiHead_G] and project (eq. 4-7)."""

    def __init__(
        self,
        d_model: int,
        n_heads_i: int,
        n_heads_e: int,
        n_heads_g: int,
        n_relations: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.branch_i = _Branch(d_model, n_heads_i)
        self.branch_e = _Branch(d_model, n_heads_e)
        self.branch_g = GraphBranch(d_model, n_heads_g, n_relations)
        self.out_proj = nn.Linear(3 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        internal_mask: torch.Tensor,
        external_mask: torch.Tensor,
        graph_mask: torch.Tensor,
        edge_rel: torch.Tensor,
    ) -> torch.Tensor:
        h_i = self.branch_i(x, internal_mask)
        h_e = self.branch_e(x, external_mask)
        h_g = self.branch_g(x, graph_mask, edge_rel)
        out = torch.cat([h_i, h_e, h_g], dim=-1)
        return self.dropout(self.out_proj(out))
