"""Relation-local query adaptation in complete split-half RoPE pairs.

No new keys, values, softmax, position encoding, or inference-time teacher.
The kernel reads the complete, time-conditioned pre-attention action hidden.
Only this kernel receives gradients from the optional grounding objective.
"""

import jax
import jax.numpy as jnp

from afterimage.config import Config


def bounded_query_delta(hidden, raw_query, kernel, config: Config):
    """[B,A,D], [B,A,N,H], [M,D,2P] -> [B,A,M,2P], FP32.

    Scale is detached. At kernel=0 the result is exactly zero, but its kernel
    derivative is nonzero for nondegenerate hidden/query inputs. No zero gate
    multiplies the zero kernel; no division by the residual norm at zero.
    """
    expected = (len(config.heads), hidden.shape[-1], 2 * config.pair_count)
    if kernel.shape != expected or hidden.shape[:2] != raw_query.shape[:2]:
        raise ValueError(f"adapter kernel/inputs mismatch; expected kernel {expected}, got {kernel.shape}")
    selected = jnp.take(raw_query, jnp.array(config.heads), axis=2)
    selected = jnp.take(selected, jnp.array(config.indices(raw_query.shape[-1])), axis=-1).astype(jnp.float32)
    scale = jax.lax.stop_gradient(jnp.sqrt(jnp.sum(jnp.square(selected), axis=-1, keepdims=True)))
    residual = jnp.einsum("bad,mdl->baml", hidden.astype(jnp.float32), kernel.astype(jnp.float32))
    bounded = residual * jax.lax.rsqrt(1.0 + jnp.sum(jnp.square(residual), axis=-1, keepdims=True))
    return config.max_relative_norm * scale * bounded


def rotate_delta(delta, positions, head_dim: int, config: Config):
    """Use the original full-head RoPE frequencies, NOT a new 48D RoPE."""
    pairs = jnp.asarray(config.pairs(head_dim), dtype=jnp.float32)
    radians = positions[..., None, None].astype(jnp.float32) / (10_000 ** (2.0 * pairs / head_dim))
    first, second = jnp.split(delta, 2, axis=-1)
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    return jnp.concatenate((first * cos - second * sin, second * cos + first * sin), axis=-1)


def image_logit_delta(hidden, raw_query, rotated_keys, positions, kernel, config: Config):
    """Return [B,M,A,I] corrections using existing post-RoPE cached keys."""
    if rotated_keys.shape[1] < config.image_token_count:
        raise ValueError("key sequence does not contain the configured fixed image slots")
    heads, head_dim = raw_query.shape[-2:]
    kv_heads = rotated_keys.shape[-2]
    if heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    delta = bounded_query_delta(hidden, raw_query, kernel, config)
    delta = rotate_delta(delta, positions, head_dim, config)
    keys = jnp.take(rotated_keys[:, : config.image_token_count], jnp.array(config.indices(head_dim)), axis=-1)
    keys = jnp.take(keys, jnp.array(config.heads) // (heads // kv_heads), axis=2).astype(jnp.float32)
    return jnp.einsum("baml,biml->bmai", delta, keys) * head_dim**-0.5
