"""Auxiliary label rules.

Default ``span`` mode: contiguous entity surface mention in prefix/future;
``token`` mode: any surface token hit (explicit weaker variant). C is always a
next-token entity hit — not a relation classification label. B allows repeats.
"""

from __future__ import annotations

from bidf_mtf.graph import make_aux_labels


def _ids(vocab, words):
    return [vocab.stoi[w] for w in words]


def test_span_mode_contiguous_mention(vocab):
    event, model_, error, score, whisper = _ids(
        vocab, ["event", "model", "error", "score", "whisper"]
    )
    # prefix=[event, model]; future=[error, score, whisper]; next=error
    y = [event, model_, error, score, whisper]
    surfaces = [
        [event, model_],  # full span in prefix
        [error],  # single-token entity, next token
        [score, error],  # order reversed in text: not a contiguous span match
        [whisper],  # future only
    ]
    labels = make_aux_labels(surfaces, y, k=2, unk_id=vocab.unk_id, mode="span")

    assert labels[0] == [1, 0, 0]
    assert labels[1] == [0, 1, 1]  # next token is future at the current boundary
    assert labels[2] == [0, 0, 1]  # span [score, error] not contiguous in future
    assert labels[3] == [0, 1, 0]


def test_token_mode_any_surface_hit(vocab):
    event, model_, error, score, whisper = _ids(
        vocab, ["event", "model", "error", "score", "whisper"]
    )
    y = [event, model_, error, score, whisper]
    surfaces = [
        [event, model_],
        [score, error],  # token 'error' next, 'score' future -> token B=1
    ]
    labels = make_aux_labels(surfaces, y, k=2, unk_id=vocab.unk_id, mode="token")
    assert labels[0] == [1, 0, 0]
    assert labels[1] == [0, 1, 1]


def test_shared_word_overlap_between_entities(vocab):
    """Two entities sharing one word: span mode keeps them distinct; token mode
    fires on the shared token for both. This overlap case must stay covered."""
    event, model_, error, score, system = _ids(
        vocab, ["event", "model", "error", "score", "system"]
    )
    # prefix=[event, model]; future=[score, system]; next=error
    y = [event, model_, error, score, system]
    surfaces = [
        [event, model_],  # full span present in prefix
        [event, system],  # shares 'event', but its full span is never contiguous
    ]
    span_labels = make_aux_labels(surfaces, y, k=2, unk_id=vocab.unk_id, mode="span")
    assert span_labels[0] == [1, 0, 0]
    assert span_labels[1] == [0, 0, 0]  # shared tokens alone do not form the span

    token_labels = make_aux_labels(surfaces, y, k=2, unk_id=vocab.unk_id, mode="token")
    assert token_labels[1] == [1, 1, 0]  # shared 'event' in prefix, 'system' future


def test_b_allows_duplicate_mentions(vocab):
    """An entity repeated in the future still gets B=1 (existence, not count)."""
    a, b = _ids(vocab, ["event", "model"])
    y = [a, b, a, b, a]  # span [a, b] recurs in the future tail
    labels = make_aux_labels([[a, b], [b]], y, k=1, unk_id=vocab.unk_id, mode="span")
    # prefix=[a]; future=[b,a,b,a]; next=b
    assert labels[0] == [0, 1, 1]  # [a,b] appears in future; next b is a surface token
    assert labels[1] == [0, 1, 1]


def test_c_fires_on_entity_initial_token(vocab):
    """C fires when the next token is the entity's first token (boundary start)
    or any internal surface token."""
    event, model_, error = _ids(vocab, ["event", "model", "error"])
    y = [error, event, model_]
    labels = make_aux_labels([[event, model_]], y, k=1, unk_id=vocab.unk_id, mode="span")
    # prefix=[error]; next=event (first token of the entity), future includes event model
    assert labels[0] == [0, 1, 1]


def test_unknown_token_never_matches(vocab):
    a, b = _ids(vocab, ["event", "model"])
    y = [a, vocab.unk_id, b]
    labels = make_aux_labels([[vocab.unk_id]], y, k=1, unk_id=vocab.unk_id, mode="span")
    assert labels[0] == [0, 0, 0]
