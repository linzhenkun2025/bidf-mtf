"""BiDF-MTF model: shared GraphTransformer / TextTransformer with a forward
generation flow and a reverse understanding flow.

Flow recap (thesis section 4.3):

Forward generation flow (main task, text -> next token):
  * GraphTransformer encodes the word-level graph, bypassing its cross sublayer
    (eq. 4-19 .. 4-21).
  * TextTransformer decodes the target prefix causally and cross-attends to the
    graph encoding (eq. 4-25 .. 4-27).
  * Vocab distribution + forward token-level copy distribution are mixed by a
    copy gate (eq. 4-28).

Reverse understanding flow (auxiliary task, entity A/B/C classification):
  * TextTransformer encodes the generated prefix, bypassing its cross sublayer
    (eq. 4-29).
  * GraphTransformer decodes graph nodes with cross-attention to the prefix text
    features (eq. 4-30 .. 4-33).
  * Three sigmoid heads predict subtasks A (mentioned), B (mentioned again),
    C (next token is this entity).

The same ``graph_layers`` and ``text_layers`` module lists are reused by both
flows, so parameters are shared. By default the prefix text features are
detached before the reverse flow, matching the original GPU-saving choice; see
``ModelConfig.aux_detach_text`` and DEVIATIONS.md.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from .attention import sinusoidal_pe
from .config import ModelConfig
from .copy import fuse_inference_copy, scatter_copy
from .modules import GraphTransformerLayer, TextTransformerLayer


class BiDFMTF(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        d = cfg.d_model

        self.embed = nn.Embedding(vocab_size, d, padding_idx=cfg.pad_id)
        self.graph_layers = nn.ModuleList(
            [GraphTransformerLayer(cfg) for _ in range(cfg.n_graph_layers)]
        )
        self.text_layers = nn.ModuleList(
            [TextTransformerLayer(cfg) for _ in range(cfg.n_text_layers)]
        )
        self.vocab_out = nn.Linear(d, vocab_size)
        self.copy_gate = nn.Linear(2 * d, 1)
        self.aux_head = nn.Linear(d, 3)

    # ---- helpers ------------------------------------------------------
    def _add_pe(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        pe = sinusoidal_pe(pos.max().item() + 1, x.size(-1), x.device)
        return x + pe[pos]

    def _pool_entities(
        self, g: torch.Tensor, ent_of_node: torch.Tensor, n_entities: int
    ) -> torch.Tensor:
        B, _, D = g.shape
        rep = g.new_zeros(B, n_entities, D)
        for b in range(B):
            for e in range(n_entities):
                idx = ent_of_node[b] == e
                if idx.any():
                    rep[b, e] = g[b, idx].mean(dim=0)
        return rep

    # ---- graph encoding (static, cacheable) ---------------------------
    def encode_graph(
        self,
        batch: Dict[str, torch.Tensor],
        cache: Optional[Dict[str, torch.Tensor]] = None,
        cache_key: Optional[str] = None,
    ) -> torch.Tensor:
        if cache is not None and cache_key is not None and cache_key in cache:
            return cache[cache_key]
        x = self.embed(batch["node_ids"])
        x = self._add_pe(x, batch["node_pos"])
        for layer in self.graph_layers:
            x = layer(
                x,
                batch["internal_mask"],
                batch["external_mask"],
                batch["graph_mask"],
                batch["edge_rel"],
                cross_kv=None,  # forward flow: bypass graph cross sublayer
            )
        if cache is not None and cache_key is not None:
            cache[cache_key] = x
        return x

    # ---- text encoding / decoding ------------------------------------
    def _text_stack(
        self,
        tokens: torch.Tensor,
        memory: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        pos = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        x = self._add_pe(self.embed(tokens), pos.expand(tokens.size(0), -1))
        for layer in self.text_layers:
            x = layer(x, memory=memory, memory_mask=memory_mask, causal=True)
        return x

    def decode_text(self, batch: Dict[str, torch.Tensor], h_enc: torch.Tensor) -> torch.Tensor:
        return self._text_stack(batch["text_in"], h_enc, batch["node_mask"])

    # ---- reverse understanding flow -----------------------------------
    def reverse_flow(self, batch: Dict[str, torch.Tensor]):
        h_text = self._text_stack(batch["prefix_ids"], None, None)
        if self.cfg.aux_detach_text:
            # Default: aux loss does not update the text side (original
            # GPU-saving constraint). The forward decoder still trains normally.
            h_text = h_text.detach()

        g = self.embed(batch["node_ids"])
        g = self._add_pe(g, batch["node_pos"])
        for layer in self.graph_layers:
            g = layer(
                g,
                batch["internal_mask"],
                batch["external_mask"],
                batch["graph_mask"],
                batch["edge_rel"],
                cross_kv=h_text,  # reverse flow: graph decoder cross to prefix text
                cross_mask=batch["prefix_mask"],
            )
        n_entities = batch["entity_mask"].size(1)
        ent_rep = self._pool_entities(g, batch["ent_of_node"], n_entities)
        aux_logits = self.aux_head(ent_rep)
        return aux_logits, g

    # ---- copy attention ----------------------------------------------
    def _copy_attention(
        self, h: torch.Tensor, h_enc: torch.Tensor, node_mask: torch.Tensor
    ):
        d = h.size(-1)
        scores = torch.matmul(h, h_enc.transpose(1, 2)) / math.sqrt(d)
        scores = scores.masked_fill(~node_mask[:, None, :], -1e9)
        alpha = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(alpha, h_enc)
        return alpha, ctx

    # ---- training forward --------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        h_enc = self.encode_graph(batch)
        h_dec = self.decode_text(batch, h_enc)

        vocab_logits = self.vocab_out(h_dec)
        alpha_vocab = torch.softmax(vocab_logits, dim=-1)

        alpha_fwd, ctx = self._copy_attention(h_dec, h_enc, batch["node_mask"] & (batch["ent_of_node"] >= 0))
        gate = torch.sigmoid(self.copy_gate(torch.cat([h_dec, ctx], dim=-1)))

        B, T, N = alpha_fwd.shape
        node_ids_exp = batch["node_ids"].unsqueeze(1).expand(B, T, N)
        node_mask_exp = (batch["node_mask"] & (batch["ent_of_node"] >= 0)).unsqueeze(1).expand(B, T, N)
        copy_vocab = scatter_copy(
            alpha_fwd.reshape(B * T, N),
            node_ids_exp.reshape(B * T, N),
            self.vocab_size,
            node_mask_exp.reshape(B * T, N),
        ).reshape(B, T, self.vocab_size)

        P = gate * copy_vocab + (1.0 - gate) * alpha_vocab

        aux_logits, h_graph_dec = self.reverse_flow(batch)
        return {
            "P": P,
            "alpha_fwd": alpha_fwd,
            "copy_gate": gate,
            "alpha_vocab": alpha_vocab,
            "aux_logits": aux_logits,
            "h_enc": h_enc,
            "h_graph_dec": h_graph_dec,
        }

    # ---- inference ----------------------------------------------------
    @torch.no_grad()
    def step_distribution(
        self,
        batch: Dict[str, torch.Tensor],
        h_enc: torch.Tensor,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """One decoding step with forward + reverse copy fusion (eq. 4-36/4-37)."""
        h_dec = self._text_stack(prefix_ids, h_enc, batch["node_mask"])
        last = h_dec[:, -1:, :]  # B,1,D
        alpha_fwd, ctx = self._copy_attention(last, h_enc, batch["node_mask"] & (batch["ent_of_node"] >= 0))
        alpha_fwd = alpha_fwd[:, 0, :]  # B,N
        ctx = ctx[:, 0, :]

        aux_logits, _ = self.reverse_flow(
            {**batch, "prefix_ids": prefix_ids, "prefix_mask": prefix_mask}
        )
        b_prob = torch.sigmoid(aux_logits[..., 1])  # B,E
        c_prob = torch.sigmoid(aux_logits[..., 2])  # B,E

        keep_entity = b_prob >= self.cfg.mask_threshold
        # Broadcast entity B-mask to valid entity-copy nodes; title/padding excluded.
        B, N = batch["node_ids"].shape
        keep_mask = batch["node_mask"] & (batch["ent_of_node"] >= 0)
        alpha_back = torch.zeros(B, N, device=batch["node_ids"].device)
        ent = batch["ent_of_node"]
        for b in range(B):
            for n in range(N):
                e = ent[b, n].item()
                if e >= 0:
                    keep_mask[b, n] = keep_entity[b, e]
                    alpha_back[b, n] = c_prob[b, e]

        vocab_copy, node_alpha, fallback = fuse_inference_copy(
            alpha_fwd=alpha_fwd,
            alpha_back=alpha_back,
            keep_mask=keep_mask,
            node_ids=batch["node_ids"],
            vocab_size=self.vocab_size,
            beta=self.cfg.beta_back,
            node_mask=batch["node_mask"] & (batch["ent_of_node"] >= 0),
        )

        vocab_logits = self.vocab_out(last)[:, 0, :]
        alpha_vocab = torch.softmax(vocab_logits, dim=-1)
        gate = torch.sigmoid(self.copy_gate(torch.cat([last[:, 0, :], ctx], dim=-1)))
        P = gate * vocab_copy + (1.0 - gate) * alpha_vocab

        return {
            "P": P,
            "node_alpha": node_alpha,
            "vocab_copy": vocab_copy,
            "keep_mask": keep_mask,
            "fallback": fallback,
            "b_prob": b_prob,
            "c_prob": c_prob,
        }

    @torch.no_grad()
    def generate(
        self,
        batch: Dict[str, torch.Tensor],
        max_len: int = 20,
    ) -> Dict[str, object]:
        device = batch["node_ids"].device
        h_enc = self.encode_graph(batch)
        bos = self.cfg.bos_id
        eos = self.cfg.eos_id

        prefix_ids = torch.full((1, 1), bos, dtype=torch.long, device=device)
        prefix_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
        outputs: list[int] = []
        fallbacks = 0

        for _ in range(max_len):
            dist = self.step_distribution(batch, h_enc, prefix_ids, prefix_mask)
            nxt = int(dist["P"].argmax(dim=-1).item())
            if bool(dist["fallback"][0]):
                fallbacks += 1
            if nxt == eos:
                break
            outputs.append(nxt)
            prefix_ids = torch.cat(
                [prefix_ids, torch.tensor([[nxt]], device=device)], dim=1
            )
            prefix_mask = torch.cat(
                [prefix_mask, torch.ones((1, 1), dtype=torch.bool, device=device)],
                dim=1,
            )

        return {"ids": outputs, "fallback_steps": fallbacks}
