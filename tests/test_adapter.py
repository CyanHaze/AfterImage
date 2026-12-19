"""CPU-sized math/attention regressions; no weights, images or network downloads."""
# ruff: noqa: SLF001

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from afterimage import Config as CoraConfig
from afterimage import adapter as adapter_ops
from afterimage.attention import add_image_delta
from afterimage.integration import scan_inputs
from openpi.models import gemma


def small_config(**kwargs):
    return dataclasses.replace(
        CoraConfig(enabled=True, layers=(0, 1), heads=(0, 3), pair_count=2, tokens_per_view=2), **kwargs
    )


def inputs():
    cfg = small_config()
    hidden = jax.random.normal(jax.random.key(1), (2, 3, 8))
    query = jax.random.normal(jax.random.key(2), (2, 3, 4, 8))
    key = jax.random.normal(jax.random.key(3), (2, 10, 2, 8))
    pos = jnp.array([[8, 9, 10], [6, 7, 8]])
    kernel = jax.random.normal(jax.random.key(4), (2, 8, 4)) * 0.1
    return cfg, hidden, query, key, pos, kernel


def test_scan_preserves_kernel_order_for_sparse_layers():
    cfg = small_config(layers=(3, 1))
    compact = jnp.arange(2 * 2 * 8 * 4, dtype=jnp.float32).reshape(2, 2, 8, 4)
    kernels, active = scan_inputs(compact, 4, cfg)
    np.testing.assert_array_equal(active, [False, True, False, True])
    np.testing.assert_array_equal(kernels[jnp.array([3, 1])], compact)
    np.testing.assert_array_equal(kernels[::2], 0)


def test_complete_pairs_and_full_head_frequencies():
    cfg = CoraConfig()
    assert cfg.pairs(256) == tuple(range(104, 128))
    assert cfg.indices(256) == tuple(range(104, 128)) + tuple(range(232, 256))
    assert dataclasses.replace(cfg, band="high").pairs(256) == tuple(range(24))
    cfg = small_config(band="custom", pair_ids=(3, 1))
    delta = jax.random.normal(jax.random.key(9), (2, 3, 2, 4))
    pos = jnp.array([[1, 31, 1000], [5, 100, 2000]])
    full = jnp.zeros((2, 3, 2, 8)).at[..., jnp.array(cfg.indices(8))].set(delta)
    expected = gemma._apply_rope(full, positions=pos)[..., jnp.array(cfg.indices(8))]
    np.testing.assert_allclose(adapter_ops.rotate_delta(delta, pos, 8, cfg), expected, atol=1e-6)


@pytest.mark.parametrize(
    "changes",
    [
        {"layers": ()},
        {"heads": (0, 0)},
        {"pair_count": 0},
        {"max_relative_norm": 0},
        {"max_relative_norm": float("nan")},
        {"band": "bad"},
        {"band": "custom", "pair_ids": (1, 1)},
        {"grounding_weight": -1},
    ],
)
def test_invalid_config(changes):
    with pytest.raises(ValueError, match=r"must|requires|unknown"):
        small_config(**changes)


def test_zero_initialization_nonzero_gradient_and_bound():
    cfg, h, q, k, pos, w = inputs()
    zero = jnp.zeros_like(w)
    delta = adapter_ops.image_logit_delta(h, q, k, pos, zero, cfg)
    np.testing.assert_array_equal(delta, 0)
    grad = jax.grad(lambda weight: adapter_ops.image_logit_delta(h, q, k, pos, weight, cfg).sum())(zero)
    assert jnp.isfinite(grad).all()
    assert jnp.linalg.norm(grad) > 0
    bounded = adapter_ops.bounded_query_delta(h, q, w * 100, cfg)
    selected_q = q[:, :, jnp.array(cfg.heads), :][..., jnp.array(cfg.indices(8))]
    assert jnp.all(
        jnp.linalg.norm(bounded, axis=-1) <= cfg.max_relative_norm * jnp.linalg.norm(selected_q, axis=-1) + 1e-6
    )
    # Exact zero Q also has finite gradients (detached normalization scale).
    grad = jax.grad(lambda weight: adapter_ops.bounded_query_delta(h, jnp.zeros_like(q), weight, cfg).sum())(zero)
    assert jnp.isfinite(grad).all()


def test_gqa_delta_equals_full_query_calculation():
    cfg, h, q, k, pos, w = inputs()
    d = adapter_ops.bounded_query_delta(h, q, w, cfg)
    full = jnp.zeros_like(q)
    for i, head in enumerate(cfg.heads):
        full = full.at[:, :, head, jnp.array(cfg.indices(8))].set(d[:, :, i])
    full = gemma._apply_rope(full, positions=pos)
    expanded_k = jnp.repeat(k[:, :6], 2, axis=2)
    expected = jnp.einsum("banh,binh->bnai", full, expanded_k) / jnp.sqrt(8)
    np.testing.assert_allclose(
        adapter_ops.image_logit_delta(h, q, k, pos, w, cfg), expected[:, jnp.array(cfg.heads)], rtol=1e-5, atol=1e-6
    )


def test_relation_scope_including_invalid_camera_and_query():
    cfg, h, q, k, pos, w = inputs()
    logits = jax.random.normal(jax.random.key(1), (2, 2, 2, 10, 10))
    mask = jnp.ones((2, 1, 10, 10), bool).at[0, :, :, 4:6].set(False).at[1, :, 7, :].set(False)
    delta = adapter_ops.image_logit_delta(h, q, k, pos, w, cfg)
    out = add_image_delta(logits, delta, mask, cfg)
    changed = np.zeros((2, 4, 10, 10), bool)
    changed[:, cfg.heads, -3:, :6] = True
    changed &= np.asarray(mask)
    difference = np.asarray(out - logits).reshape(changed.shape)
    np.testing.assert_array_equal(difference[~changed], 0)
    assert np.any(difference[changed] != 0)


def tiny_module(monkeypatch, *, dtype="float32", enabled=True):
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    cfg = small_config(enabled=enabled)
    c = gemma.Config(width=8, depth=2, mlp_dim=16, num_heads=4, num_kv_heads=2, head_dim=8)
    m = gemma.Module(configs=[c, c], embed_dtype=dtype, adarms=True, cora_adapter=cfg)
    _, variables = m.init_with_output(jax.random.key(0), use_adarms=[False, True], method=gemma.Module.init)
    # Pretrained AdaRMS gates are not all zero. Open gates in this random toy
    # model so an attention edit is observable at the output / flow objective.
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1"):
        dense = variables["params"]["layers"][name]["Dense_0"]
        dense["bias"] = dense["bias"].at[:, -8:].set(0.5)
    return m, variables


def module_inputs():
    prefix = jax.random.normal(jax.random.key(11), (2, 8, 8))
    suffix = jax.random.normal(jax.random.key(12), (2, 3, 8))
    valid = jnp.ones((2, 11), bool).at[0, 4:6].set(False).at[1, 7].set(False)
    mask = valid[:, :, None] & valid[:, None, :]
    mask = mask.at[:, :8, 8:].set(False)
    positions = jnp.cumsum(valid, axis=1) - 1
    cond = [None, jax.random.normal(jax.random.key(13), (2, 8))]
    return [prefix, suffix], positions, mask, cond
