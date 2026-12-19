"""Redistribute attention over valid image keys without changing their total mass."""

import jax
import jax.numpy as jnp

from afterimage.config import Config


def preserve_image_mass(stock, delta, valid):
    """Return an additive image-only correction, in FP32, with unchanged log Z.

    Centering before logsumexp avoids subtracting large absolute logit offsets.
    Finite sentinels make all-masked rows well defined, including their gradients.
    At delta=0 the value is exactly zero without suppressing its derivative.
    """
    stock = stock.astype(jnp.float32)
    delta = delta.astype(jnp.float32)
    floor = jnp.float32(-1e30)
    origin = jnp.max(jnp.where(valid, stock, floor), axis=-1, keepdims=True)
    centered = jnp.where(valid, stock - origin, floor)
    proposed = jnp.where(valid, centered + delta, floor)
    shift = jax.nn.logsumexp(proposed, axis=-1, keepdims=True) - jax.nn.logsumexp(centered, axis=-1, keepdims=True)
    return jnp.where(valid, delta - shift, 0.0)


def add_image_delta(logits, delta, attn_mask, config: Config):
    """[B,K,G,T,S] logits; leave all non-target entries unchanged."""
    b, k, g, t, s = logits.shape
    action_count = delta.shape[2]
    if delta.shape != (b, len(config.heads), action_count, config.image_token_count) or action_count > t:
        raise ValueError("invalid Action-to-Image delta shape")
    if attn_mask.shape != (b, 1, t, s):
        raise ValueError("invalid attention mask shape")
    valid = attn_mask[:, :, -action_count:, : config.image_token_count]
    flat = logits.reshape(b, k * g, t, s)
    image_logits = flat[:, jnp.array(config.heads), -action_count:, : config.image_token_count]
    delta = preserve_image_mass(image_logits, delta, valid)
    delta = jnp.where(valid, delta, 0.0).astype(logits.dtype)
    flat = flat.at[:, jnp.array(config.heads), -action_count:, : config.image_token_count].add(delta)
    return flat.reshape(logits.shape)
