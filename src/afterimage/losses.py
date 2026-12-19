"""Region supervision and diagnostics for the selected heads and queries."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from afterimage.attention import preserve_image_mass
from afterimage.config import Config


class RouteStats(NamedTuple):
    """Columns of the per-example tensor carried through the layer scan."""

    loss: jax.Array
    conditional_mass: jax.Array
    image_mass: jax.Array
    mass_error: jax.Array
    valid_fraction: jax.Array

    @classmethod
    def unpack(cls, values):
        return cls(*jnp.moveaxis(values, -1, 0))


def route_statistics(stock_logits, delta, attn_mask, targets, config: Config):
    """[B,5]: loss, conditional region mass, image mass, conservation error, validity.

    Pool *actual shared-softmax masses* across the selected heads before taking
    the conditional ratio. This is not an equal mean of per-head image softmaxes.
    Each layer supplies detached baseline inputs and its own kernel's delta, so
    the loss cannot update another layer or the backbone. Empty targets contribute
    zero, with valid-example renormalization for the outer batch mean.
    """
    b, k, g, t, s = stock_logits.shape
    n = delta.shape[2]
    count = config.supervised_queries
    if count > n or targets.shape != (b, config.image_token_count):
        raise ValueError("CORA target or supervised action-query shape mismatch")
    selected = stock_logits.reshape(b, k * g, t, s)[:, jnp.array(config.heads), -n:, :]
    stock = jax.lax.stop_gradient(selected[:, :, :count].astype(jnp.float32))
    valid = attn_mask[:, :, -n:, :][:, :, :count]
    image_valid = valid[..., : config.image_token_count]
    image_stock = stock[..., : config.image_token_count]
    correction = preserve_image_mass(image_stock, delta[:, :, :count], image_valid)
    updated = stock.at[..., : config.image_token_count].add(correction)
    floor = jnp.float32(-1e30)
    masked = jnp.where(valid, updated, floor)
    log_z = jax.nn.logsumexp(masked, axis=-1)
    image = masked[..., : config.image_token_count]
    log_image = jax.nn.logsumexp(image, axis=-1) - log_z
    has_image = jnp.any(image_valid, axis=-1)
    log_image = jnp.where(has_image, log_image, floor)
    target = jax.lax.stop_gradient(targets.astype(jnp.float32))[:, None, None, :]
    target_valid = image_valid & (target > 0)
    target_logits = jnp.where(target_valid, image + jnp.log(jnp.maximum(target, 1e-30)), floor)
    log_target = jax.nn.logsumexp(target_logits, axis=-1) - log_z
    has_target = jnp.any(target_valid, axis=-1)[:, 0, :]
    log_target = jnp.where(has_target[:, None, :], log_target, floor)
    loss = jax.nn.logsumexp(log_image, axis=1) - jax.nn.logsumexp(log_target, axis=1)
    loss = jnp.where(has_target, jnp.maximum(loss, 0), 0)
    query_count = jnp.maximum(has_target.sum(axis=-1), 1)
    example_valid = has_target.any(axis=-1)
    weight = b / jnp.maximum(example_valid.sum(), 1)
    per_example = loss.sum(axis=-1) / query_count * weight
    region = jnp.where(has_target, jnp.exp(-loss), 0).sum(axis=-1) / query_count * weight
    image_mass = jnp.exp(log_image).mean(axis=(1, 2))
    stock_masked = jnp.where(valid, stock, floor)
    stock_log_image = jax.nn.logsumexp(stock_masked[..., : config.image_token_count], axis=-1)
    stock_log_image -= jax.nn.logsumexp(stock_masked, axis=-1)
    stock_mass = jnp.where(has_image, jnp.exp(stock_log_image), 0)
    error = jnp.max(jnp.abs(jnp.exp(log_image) - stock_mass), axis=(1, 2))
    stats = RouteStats(per_example, region, image_mass, error, example_valid.astype(jnp.float32))
    return jnp.stack(stats, axis=-1)
