"""Connect CORA to the scanned action expert without owning any Flax parameters."""

import jax
import jax.numpy as jnp

from afterimage.adapter import image_logit_delta
from afterimage.attention import add_image_delta
from afterimage.config import Config
from afterimage.losses import RouteStats
from afterimage.losses import route_statistics


def scan_inputs(kernel, depth: int, config: Config):
    """Expand compact adapter weights along the layer axis only for the scan."""
    layers = jnp.asarray(config.layers)
    kernels = jnp.zeros((depth, *kernel.shape[1:]), jnp.float32).at[layers].set(kernel)
    active = jnp.zeros((depth,), dtype=bool).at[layers].set(True)
    return kernels, active


def apply_cora(
    logits,
    *,
    config: Config,
    action_hidden,
    raw_queries,
    rotated_keys,
    positions,
    attn_mask,
    kernel,
    active,
    targets,
    scale,
):
    """Update action-to-image logits and optionally report region supervision.

    The prefix pass has no action hidden states. During cached decoding, only
    the queries for the current suffix are present, but the keys include the prefix.
    """
    batch = logits.shape[0]
    if not config.enabled:
        return logits, jnp.zeros((batch,), dtype=jnp.float32)

    empty = jnp.zeros((batch, len(RouteStats._fields)), dtype=jnp.float32)
    if action_hidden is None:
        return logits, empty
    if action_hidden.shape[1] <= config.action_query_offset:
        raise ValueError("action expert suffix is shorter than the configured query offset")

    hidden = action_hidden[:, config.action_query_offset :]
    queries = raw_queries[:, -hidden.shape[1] :]
    action_positions = positions[:, -hidden.shape[1] :]

    def adapt(_):
        strength = jnp.clip(jnp.asarray(scale, jnp.float32), 0, 1)
        delta = image_logit_delta(hidden, queries, rotated_keys, action_positions, kernel, config)
        updated = add_image_delta(logits, delta * strength, attn_mask, config)
        if targets is None:
            return updated, empty

        # The policy branch keeps its gradients. Recompute the region branch
        # with only this layer's kernel connected, including across adapters.
        local_delta = image_logit_delta(
            jax.lax.stop_gradient(hidden),
            jax.lax.stop_gradient(queries),
            jax.lax.stop_gradient(rotated_keys),
            action_positions,
            kernel,
            config,
        )
        return updated, route_statistics(logits, local_delta * strength, attn_mask, targets, config)

    return jax.lax.cond(active, adapt, lambda _: (logits, empty), None)
