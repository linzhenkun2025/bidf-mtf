"""Word-level graph construction and auxiliary-label (A/B/C) derivation.

Node layout (thesis section 4.2.1.1, eq. 4-1): every word of every entity, plus
every word of the title (the title is treated as one independent pseudo-entity),
becomes a graph node. Relations are *not* nodes; they are carried as relation
matrices / relation ids on edges.

Spaces (thesis fig. 4-4, eqs. 4-8..4-14):
  * Internal (I): words inside the same entity/title span attend to each other.
  * External (E): every valid node attends to every valid node.
  * Graph (G): first-order neighbours defined by the triples, with an inverse
    edge added for every directed triple (r_inv), mirroring the Levi-style
    conversion described in section 4.2.1.2.

Auxiliary labels (default `span` mode; a weaker `token` any-hit variant exists):
  * A[e]: entity e's contiguous surface span appears in the prefix y[:k].
  * B[e]: entity e's span appears again in the future y[k:] (existence flag;
    repeated mentions keep B = 1).
  * C[e]: the next output token y[k] hits the entity surface (including its
    first token at a boundary).
This is a node/entity content-understanding task, **not** a relation
classification task.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .vocab import Vocab


def collect_relations(records: Sequence[dict]) -> List[str]:
    rels: List[str] = []
    for rec in records:
        for _h, r, _t in rec.get("triples", []):
            if r not in rels:
                rels.append(r)
    return rels


def build_sample(
    rec: dict,
    vocab: Vocab,
    relations: List[str],
) -> Dict[str, object]:
    """Convert one raw record into word-level graph structures (python lists)."""
    rel_to_id = {r: i for i, r in enumerate(relations)}
    n_rel = len(relations)

    entities: List[List[str]] = rec["entities"]
    title: List[str] = rec["title"]

    node_words: List[str] = []
    spans: List[tuple[int, int]] = []
    ent_of_node: List[int] = []
    entity_surface: List[List[int]] = []

    # Real entities first.
    for e_idx, entity in enumerate(entities):
        start = len(node_words)
        node_words.extend(entity)
        end = len(node_words)
        spans.append((start, end))
        ent_of_node.extend([e_idx] * (end - start))
        # Ordered surface token ids, kept for contiguous span matching.
        entity_surface.append(vocab.encode(entity))

    # Title pseudo-entity last (its nodes are not aux-label prediction targets).
    title_start = len(node_words)
    node_words.extend(title)
    title_end = len(node_words)
    title_span = (title_start, title_end)
    spans.append(title_span)
    ent_of_node.extend([-1] * (title_end - title_start))

    node_ids = vocab.encode(node_words)
    n = len(node_ids)
    adj = [[False] * n for _ in range(n)]
    edge_rel = [[-1] * n for _ in range(n)]

    for h, r, t in rec.get("triples", []):
        if h >= len(entities) or t >= len(entities):
            continue
        r_id = rel_to_id.get(r, -1)
        h_start, h_end = spans[h]
        t_start, t_end = spans[t]
        for u in range(h_start, h_end):
            for v in range(t_start, t_end):
                adj[u][v] = True
                edge_rel[u][v] = r_id
                # inverse relation r_inv
                adj[v][u] = True
                edge_rel[v][u] = n_rel + r_id

    text_ids = vocab.encode(rec["text"])

    return {
        "id": rec.get("id", ""),
        "node_ids": node_ids,
        "node_words": node_words,
        "spans": spans,
        "ent_of_node": ent_of_node,
        "entity_surface": entity_surface,
        "adj": adj,
        "edge_rel": edge_rel,
        "text_ids": text_ids,
        "n_entities": len(entities),
    }


def _span_in(span: List[int], seq: List[int]) -> bool:
    """True if `span` occurs as a contiguous subsequence of `seq` (order kept)."""
    if not span or len(span) > len(seq):
        return False
    n = len(span)
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == span:
            return True
    return False


def make_aux_labels(
    entity_surface: List[List[int]],
    y_ids: List[int],
    k: int,
    unk_id: int,
    mode: str = "span",
) -> List[List[int]]:
    """Return A/B/C label matrix, shape [E, 3].

    y_ids: target token ids without BOS/EOS. k: prefix length; next token y[k],
    future y[k:]. Matching is by vocabulary id; UNK never counts as a match.

    mode:
      * ``"span"`` (default, faithful to the thesis entity-mention notion):
        A/B require the entity's contiguous surface span to appear in the
        prefix / future tail. C = next token hits any surface token (including
        the entity's first token, i.e. the entity starts at this boundary).
      * ``"token"`` (token-aligned variant): A/B fire on any surface token
        appearing in the prefix / future, even if the full span does not
        occur. This is a weaker, token-level diagnostic, not full span
        semantics.

    C is always a next-token entity hit; it is never a relation classification
    label. B is an existence flag: repeated future mentions keep B = 1.
    """
    prefix = y_ids[:k]
    future = y_ids[k:]  # include the next output: it is still future at this boundary
    next_id = y_ids[k] if k < len(y_ids) else unk_id

    labels: List[List[int]] = []
    for span in entity_surface:
        if not span or (mode == "span" and unk_id in span):
            labels.append([0, 0, 0])
            continue
        span = [w for w in span if w != unk_id]
        if not span:
            labels.append([0, 0, 0])
            continue
        surface = set(span)
        if mode == "span":
            a = int(_span_in(span, prefix))
            b = int(_span_in(span, future))
        elif mode == "token":
            a = int(bool(surface & set(prefix)))
            b = int(bool(surface & set(future)))
        else:
            raise ValueError(f"unknown label mode: {mode!r}")
        c = int(next_id in surface)
        labels.append([a, b, c])
    return labels
