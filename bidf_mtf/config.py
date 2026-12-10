"""Configuration dataclasses for BiDF-MTF."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Model hyper-parameters.

    Defaults are deliberately small so the toy smoke train runs on CPU. The
    thesis-scale dimensions (512/448, FFN 2048, 6 layers for AGENDA; 256,
    FFN 1024, 4/2 layers for WebNLG) are documented in README, not baked in.
    """

    vocab_size: int = 0
    d_model: int = 64
    n_heads_i: int = 2  # internal-space heads (thesis beta_I)
    n_heads_e: int = 2  # external-space heads (thesis beta_E)
    n_heads_g: int = 2  # graph-space heads (thesis beta_G)
    n_graph_layers: int = 2
    n_text_layers: int = 2
    n_text_heads: int = 2
    d_ff: int = 128
    n_relations: int = 10  # relation types in the graph (excluding inverses)
    dropout: float = 0.1
    beta_back: float = 0.4  # weight factor for reverse copy probability (thesis beta)
    mask_threshold: float = 0.5  # subtask (b) threshold for the copy mask
    label_smoothing: float = 0.0
    # Original training (GPU constrained): aux loss does not update the text
    # side. Default mirrors that: detach prefix text features before the reverse
    # flow. Set False to let aux gradients flow into the shared TextTransformer.
    aux_detach_text: bool = True
    # A/B label construction: "span" = contiguous entity surface mention
    # (faithful to the thesis); "token" = any surface token hit (token-aligned
    # variant). C is next-token entity hit in both modes.
    label_mode: str = "span"
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3


@dataclass
class TrainConfig:
    """Training hyper-parameters for the toy pipeline."""

    epochs: int = 30
    batch_size: int = 4
    lr: float = 1e-3
    aux_weight: float = 0.15  # lambda in L = L_gen + lambda * L_aux
    grad_accum_steps: int = 1  # thesis uses 4; toy default 1
    max_prefix_len: int = 32
    seed: int = 42
    device: str = "cpu"
    log_every: int = 10
    output_dir: str = "runs/toy"
