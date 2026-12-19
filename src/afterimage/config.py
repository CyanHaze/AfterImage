"""Adapter settings shared by model construction, training and checkpoint validation."""

import dataclasses
import math
from typing import Literal


@dataclasses.dataclass(frozen=True)
class Config:
    enabled: bool = False
    # Zero-based indices in the action expert.
    layers: tuple[int, ...] = (15, 16, 17)
    heads: tuple[int, ...] = (0, 1)
    pair_count: int = 24
    band: Literal["low", "high", "custom"] = "low"
    pair_ids: tuple[int, ...] = ()
    max_relative_norm: float = 0.25
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    tokens_per_view: int = 256
    grounding_weight: float = 0.0
    supervised_queries: int = 1
    # Number of leading action-expert suffix tokens that are not actions.
    # pi0.5 has none; stock pi0 has one continuous state token.
    action_query_offset: int = 0

    def __post_init__(self):
        for name in ("layers", "heads"):
            indices = getattr(self, name)
            if not indices or len(set(indices)) != len(indices) or any(i < 0 for i in indices):
                raise ValueError(f"{name} must contain unique nonnegative indices")
        if self.pair_count <= 0 or self.tokens_per_view <= 0 or self.supervised_queries <= 0:
            raise ValueError("pair_count, tokens_per_view and supervised_queries must be positive")
        if self.action_query_offset < 0:
            raise ValueError("action_query_offset must be nonnegative")
        if not self.image_keys or len(set(self.image_keys)) != len(self.image_keys):
            raise ValueError("image_keys must contain unique ordered view names")
        if self.band not in ("low", "high", "custom"):
            raise ValueError("band must be low, high or custom")
        if self.band != "custom" and self.pair_ids:
            raise ValueError("pair_ids may only be supplied with band=custom")
        if self.band == "custom" and (
            len(self.pair_ids) != self.pair_count or len(set(self.pair_ids)) != self.pair_count
        ):
            raise ValueError("custom band requires pair_count unique pair_ids")
        if not math.isfinite(self.max_relative_norm) or not 0 < self.max_relative_norm <= 1:
            raise ValueError("max_relative_norm must be finite and in (0, 1]")
        if not math.isfinite(self.grounding_weight) or self.grounding_weight < 0:
            raise ValueError("grounding_weight must be finite and nonnegative")
        if self.grounding_weight and not self.enabled:
            raise ValueError("grounding requires an enabled adapter")

    @property
    def image_token_count(self) -> int:
        return len(self.image_keys) * self.tokens_per_view

    def validate_model(self, *, depth: int, heads: int, head_dim: int):
        if max(self.layers) >= depth or max(self.heads) >= heads:
            raise ValueError("adapter layer/head index exceeds model dimensions")
        self.indices(head_dim)

    def pairs(self, head_dim: int) -> tuple[int, ...]:
        if head_dim % 2 or self.pair_count > head_dim // 2:
            raise ValueError("adapter needs complete pairs within an even head dimension")
        if self.band == "low":
            return tuple(range(head_dim // 2 - self.pair_count, head_dim // 2))
        if self.band == "high":
            return tuple(range(self.pair_count))
        if any(i < 0 or i >= head_dim // 2 for i in self.pair_ids):
            raise ValueError("custom pair index outside head dimension")
        return self.pair_ids

    def indices(self, head_dim: int) -> tuple[int, ...]:
        pairs = self.pairs(head_dim)
        return pairs + tuple(i + head_dim // 2 for i in pairs)
