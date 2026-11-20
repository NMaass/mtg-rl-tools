"""RL-facing helpers for MTG CABT games.

The modules in this package intentionally avoid a hard dependency on Gymnasium
or Stable-Baselines. They expose the same core pieces those frameworks need —
``reset`` / ``step`` / action masks / terminal rewards — while staying usable in
this repository's dependency-free Python test gate.
"""

from .card_embeddings import (
    CardEmbeddingStore,
    format_card_oracle,
    resolve_embedding_backend,
)
from .causal_reward import (
    CAUSAL_FACTOR_NAMES,
    CAUSAL_MODES,
    DEFAULT_SCM_WEIGHTS,
    StrategicCausalModel,
    compute_backward_gae,
    compute_per_factor_gae,
    extract_causal_factors,
    factor_vector,
    pearson_corr,
    summarize_game_attribution,
)
from .env import (
    DiscreteActionSpace,
    InvalidActionError,
    MagicCabtEnv,
    action_mask,
    terminal_reward,
)
from .league import LeaguePool, pfsp_weight
from .parallel_rollout import ParallelRolloutPool
from .situations import (
    builtin_situations,
    evaluate_agent_on_situations,
    format_markdown_report,
    load_custom_situations,
)

__all__ = [
    "CardEmbeddingStore",
    "format_card_oracle",
    "resolve_embedding_backend",
    "CAUSAL_FACTOR_NAMES",
    "CAUSAL_MODES",
    "DEFAULT_SCM_WEIGHTS",
    "StrategicCausalModel",
    "compute_backward_gae",
    "compute_per_factor_gae",
    "extract_causal_factors",
    "factor_vector",
    "pearson_corr",
    "summarize_game_attribution",
    "DiscreteActionSpace",
    "InvalidActionError",
    "MagicCabtEnv",
    "action_mask",
    "terminal_reward",
    "LeaguePool",
    "pfsp_weight",
    "ParallelRolloutPool",
    "builtin_situations",
    "evaluate_agent_on_situations",
    "format_markdown_report",
    "load_custom_situations",
]
