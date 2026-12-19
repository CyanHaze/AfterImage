"""CORA math, real scanned attention, RGB/mask alignment, and label identity."""
# White-box model tests intentionally use small synthetic arrays and local imports.
# ruff: noqa: PLC0415, SLF001, PT018

import copy
import dataclasses

import augmax
import flax.linen as nn
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_adapter import inputs
from test_adapter import module_inputs
from test_adapter import tiny_module

from afterimage import Config as CoraConfig
from afterimage import adapter as adapter_ops
from afterimage.attention import add_image_delta
from afterimage.losses import route_statistics
from openpi import transforms
from openpi.models import gemma
from openpi.models import model as model_lib
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.policies import libero_policy


def test_mass_conservation_scope_and_empty_rows():
    cfg, h, q, k, pos, w = inputs()
    logits = jax.random.normal(jax.random.key(60), (2, 2, 2, 10, 10))
    mask = jnp.ones((2, 1, 10, 10), bool).at[0, :, :, 4:6].set(False).at[1, :, 7, :].set(False)
    delta = adapter_ops.image_logit_delta(h, q, k, pos, w, cfg)
    out = add_image_delta(logits, delta, mask, cfg)
    p = jax.nn.softmax(jnp.where(mask[:, :, None], logits, -1e30), -1)
    pp = jax.nn.softmax(jnp.where(mask[:, :, None], out, -1e30), -1)
    np.testing.assert_allclose(p[..., :6].sum(-1), pp[..., :6].sum(-1), atol=2e-7)
    np.testing.assert_allclose(p[..., 6:], pp[..., 6:], atol=2e-7)
    assert np.max(np.abs(p[..., :6] - pp[..., :6])) > 1e-5
    np.testing.assert_array_equal(out[..., 6:], logits[..., 6:])
    np.testing.assert_array_equal(out[:, :, :, :7], logits[:, :, :, :7])
    empty = jnp.zeros_like(mask)
    value, grad = jax.value_and_grad(lambda d: add_image_delta(logits, d, empty, cfg).sum())(delta)
    assert jnp.isfinite(value) and jnp.isfinite(grad).all()
    np.testing.assert_array_equal(grad, 0)


def test_zero_identity_and_nonzero_route_gradient():
    cfg, h, q, k, pos, w = inputs()
    cfg = dataclasses.replace(cfg, supervised_queries=2)
    logits = jax.random.normal(jax.random.key(61), (2, 2, 2, 10, 10))
    mask = jnp.ones((2, 1, 10, 10), bool)
    targets = jnp.zeros((2, 6)).at[:, 0].set(1)
    zero = jnp.zeros_like(w)

    def objective(weight, hidden, query, key, stock):
        delta = adapter_ops.image_logit_delta(
            jax.lax.stop_gradient(hidden), jax.lax.stop_gradient(query), jax.lax.stop_gradient(key), pos, weight, cfg
        )
        return route_statistics(stock, delta, mask, targets, cfg)[:, 0].mean()

    grads = jax.jit(jax.grad(objective, argnums=(0, 1, 2, 3, 4)))(zero, h, q, k, logits)
    assert jnp.linalg.norm(grads[0]) > 0
    for grad in grads[1:]:
        np.testing.assert_array_equal(grad, 0)
    d = adapter_ops.image_logit_delta(h, q, k, pos, zero, cfg)
    np.testing.assert_array_equal(add_image_delta(logits, d, mask, cfg), logits)


def test_route_is_actual_pooled_head_mass_and_query_prefix_only():
    cfg, h, q, k, pos, w = inputs()
    cfg = dataclasses.replace(cfg, supervised_queries=2)
    logits = jax.random.normal(jax.random.key(62), (2, 2, 2, 10, 10))
    # Strongly unequal visual mass across heads catches equal-head conditional averaging.
    logits = logits.at[:, 0, 0, :, :6].add(4)
    mask = jnp.ones((2, 1, 10, 10), bool).at[:, :, :, 4:6].set(False)
    targets = jnp.zeros((2, 6)).at[0, 0].set(1).at[0, 2].set(0.5).at[1, 4].set(1)
    delta = adapter_ops.image_logit_delta(h, q, k, pos, w, cfg)
    stats = route_statistics(logits, delta, mask, targets, cfg)
    out = add_image_delta(logits, delta, mask, cfg).reshape(2, 4, 10, 10)
    selected = out[:, jnp.array(cfg.heads), -3:-1, :]
    p = jax.nn.softmax(jnp.where(mask[:, :, -3:-1], selected, -1e30), -1)
    ratio = (p[..., :6] * targets[:, None, None]).sum(axis=(1, 3)) / p[..., :6].sum(axis=(1, 3))
    np.testing.assert_allclose(stats[0, 0] / 2, -jnp.log(ratio[0]).mean(), atol=1e-6)
    assert stats[1, 0] == 0 and stats[1, 4] == 0
    grad = jax.grad(lambda d: route_statistics(logits, d, mask, targets, cfg)[:, 0].mean())(delta)
    np.testing.assert_array_equal(grad[:, :, 2:], 0)
    assert jnp.linalg.norm(grad[:, :, :2]) > 0
    for m in (mask, jnp.zeros_like(mask)):
        value, grad = jax.value_and_grad(
            lambda d, m=m: route_statistics(logits * 10000, d, m, jnp.zeros_like(targets), cfg)[:, 0].sum()
        )(delta)
        assert value == 0 and jnp.isfinite(grad).all()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_real_scan_cache_scale_off_and_aux_isolation(monkeypatch, dtype):
    module, variables = tiny_module(monkeypatch, dtype=dtype)
    cfg = dataclasses.replace(module.cora_adapter, supervised_queries=2)
    module = dataclasses.replace(module, cora_adapter=cfg)
    stock = dataclasses.replace(module, cora_adapter=dataclasses.replace(cfg, enabled=False))
    stock_vars = copy.deepcopy(variables)
    del stock_vars["params"]["low24_kernel"]
    xs, positions, mask, cond = module_inputs()
    reference, _ = stock.apply(stock_vars, xs, positions, mask, adarms_cond=cond)
    zero, _ = module.apply(variables, xs, positions, mask, adarms_cond=cond)
    np.testing.assert_array_equal(reference[1], zero[1])
    shape = variables["params"]["low24_kernel"].shape
    variables["params"]["low24_kernel"] = jax.random.normal(jax.random.key(63), shape) * 0.1
    active, _ = module.apply(variables, xs, positions, mask, adarms_cond=cond)
    off, _ = module.apply(variables, xs, positions, mask, adarms_cond=cond, cora_scale=0.0)
    np.testing.assert_array_equal(reference[1], off[1])
    assert jnp.max(jnp.abs(active[1].astype(float) - off[1].astype(float))) > 0
    _, cache = module.apply(variables, [xs[0], None], positions[:, :8], mask[:, :8, :8])
    cached, _ = module.apply(variables, [None, xs[1]], positions[:, 8:], mask[:, 8:], adarms_cond=cond, kv_cache=cache)
    np.testing.assert_allclose(cached[1].astype(float), active[1].astype(float), atol=1e-6, rtol=1e-5)
    targets = jnp.zeros((2, 6)).at[:, 0].set(1)

    def route(weights):
        _, _, stats = module.apply(
            {"params": weights}, xs, positions, mask, adarms_cond=cond, cora_targets=targets, return_cora_aux=True
        )
        return stats[:, 0].mean()

    grad = jax.jit(jax.grad(route))(variables["params"])
    assert jnp.linalg.norm(grad["low24_kernel"]) > 0
    for path, leaf in jax.tree_util.tree_flatten_with_path(grad)[0]:
        if "low24_kernel" not in jax.tree_util.keystr(path):
            np.testing.assert_array_equal(leaf, 0)
    # A downstream task-like objective must also backpropagate through CORA.
    grad = jax.grad(
        lambda w: jnp.square(
            module.apply({"params": w}, xs, positions, mask, adarms_cond=cond)[0][1].astype(jnp.float32)
        ).mean()
    )(variables["params"])
    assert jnp.linalg.norm(grad["low24_kernel"]) > 0


def test_joint_geometry_matches_rgb_and_retains_stock_augmentation(monkeypatch):
    cfg = pi0_config.Pi0Config(pi05=True)
    obs = cfg.fake_obs()
    pixel = np.zeros((1, 3, 224, 224), np.float32)
    pixel[:, :, 40:130, 80:150] = 1
    images = {key: jnp.repeat(jnp.asarray(pixel[:, i, ..., None]), 3, -1) * 2 - 1 for i, key in enumerate(obs.images)}
    obs = dataclasses.replace(obs, images=images, cora_pixel_mask=jnp.asarray(pixel))
    plain = dataclasses.replace(obs, cora_object_mask=None)
    rng = jax.random.key(64)
    a = model_lib.preprocess_observation(rng, obs, train=True)
    b = model_lib.preprocess_observation(rng, plain, train=True)
    for key in a.images:
        np.testing.assert_array_equal(a.images[key], b.images[key])
    jitter = augmax.ColorJitter
    monkeypatch.setattr(augmax, "ColorJitter", lambda **kwargs: jitter(brightness=0, contrast=0, saturation=0))
    aligned = model_lib.preprocess_observation(rng, obs, train=True)
    for i, key in enumerate(aligned.images):
        rgb = (aligned.images[key][..., 0] + 1) / 2
        expected = rgb.reshape(1, 16, 14, 16, 14).mean(axis=(2, 4)).reshape(1, 256)
        np.testing.assert_allclose(aligned.cora_object_mask[:, i], expected, atol=2e-7)
    assert aligned.cora_pixel_mask is None
    assert not np.array_equal(aligned.cora_object_mask[:, 0], aligned.cora_object_mask[:, 1])


def test_resize_and_invalid_pixels():
    raw = libero_policy.make_libero_example()
    raw["observation/image"] = np.zeros((256, 256, 3), np.uint8)
    raw["observation/wrist_image"] = np.zeros((256, 256, 3), np.uint8)
    raw["cora_base_mask"] = np.zeros((256, 256), np.float32)
    raw["cora_base_mask"][40:100, 60:160] = 1
    raw["cora_wrist_mask"] = raw["cora_base_mask"].copy()
    raw["observation/image"][:] = raw["cora_base_mask"][..., None] * 255
    data = libero_policy.LiberoInputs(model_lib.ModelType.PI05)(raw)
    result = transforms.ResizeImages(224, 224)(data)
    np.testing.assert_allclose(result["cora_pixel_mask"][0], result["image"]["base_0_rgb"][..., 0] / 255, atol=1 / 255)
    for bad in (np.ones((16, 16)), np.full((256, 256), 255), np.full((256, 256), np.nan)):
        with pytest.raises(ValueError, match="CORA"):
            libero_policy.LiberoInputs(model_lib.ModelType.PI05)({**raw, "cora_base_mask": bad})


class PatchVision(nn.Module):
    num_classes: int
    variant: str
    pool_type: str
    scan: bool
    dtype_mm: str

    @nn.compact
    def __call__(self, images, *, train=False):
        patches = images.reshape(len(images), 16, 14, 16, 14, 3).mean(axis=(2, 4)).reshape(len(images), 256, 3)
        return nn.Dense(self.num_classes)(patches), None


@pytest.mark.parametrize("pi05", [False, True])
def test_loss_optimizer_sampling_and_checkpoint_restore(monkeypatch, pi05):
    import optax

    from openpi.training import config as training_config
    from openpi.training import utils as training_utils
    from scripts import train

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(pi0._siglip, "Module", PatchVision)
    adapter = CoraConfig(
        enabled=True,
        action_query_offset=0 if pi05 else 1,
        layers=(2, 3),
        heads=(0, 1),
        pair_count=2,
        grounding_weight=0.05,
        supervised_queries=5,
    )
    cfg = pi0_config.Pi0Config(
        pi05=pi05,
        dtype="float32",
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=4,
        action_horizon=5,
        max_token_len=3,
        cora_adapter=adapter,
        cora_patch_targets=True,
        disable_spatial_augmentation=True,
    )
    model = cfg.create(jax.random.key(70))
    params = nnx.state(model).to_pure_dict()
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1") if pi05 else ():
        dense = params["PaliGemma"]["llm"]["layers"][name]["Dense_0"]
        dense["bias"] = dense["bias"].at[:, -64:].set(0.5)
    model = cfg.load(params)
    obs, actions = cfg.fake_obs(), cfg.fake_act()
    rgb = jax.random.uniform(jax.random.key(71), (1, 224, 224, 3), minval=-1, maxval=1)
    obs = dataclasses.replace(
        obs,
        images=dict.fromkeys(obs.images, rgb),
        cora_object_mask=jnp.zeros((1, 3, 256)).at[:, :2, 20:100].set(1),
        image_masks={**obs.image_masks, "right_wrist_0_rgb": jnp.array([False])},
    )
    loss_fn = nnx.jit(lambda m: m.compute_loss_components(jax.random.key(72), obs, actions, train=True))
    components = loss_fn(model)
    assert components["grounding"].mean() > 0
    assert components["route_valid_fraction"].mean() == 1
    assert components["route_mass_error"].max() < 2e-6
    np.testing.assert_allclose(components["total"], components["flow"] + 0.05 * components["grounding"][:, None])
    grad = nnx.jit(
        nnx.grad(lambda m: m.compute_loss_components(jax.random.key(72), obs, actions, train=True)["grounding"].mean())
    )(model)
    for path, value in grad.flat_state().items():
        if "low24_kernel" not in path:
            np.testing.assert_array_equal(value.value, 0)
        else:
            assert jnp.linalg.norm(value.value) > 0
    recipe = dataclasses.replace(
        training_config.get_config("debug_pi05"), model=cfg, freeze_filter=cfg.get_freeze_filter()
    )
    graph, state = nnx.split(model)
    tx = optax.adam(1e-3)
    initial = training_utils.TrainState(
        step=0, params=state, model_def=graph, tx=tx, opt_state=tx.init(state), ema_decay=None
    )
    updated, metrics = jax.jit(lambda s: train.train_step(recipe, jax.random.key(73), s, (obs, actions)))(initial)
    assert updated.step == 1 and jnp.isfinite(metrics["loss"])
    assert metrics["route_valid_fraction"] == 1
    trained = updated.params.to_pure_dict()
    assert jnp.linalg.norm(trained["PaliGemma"]["llm"]["low24_kernel"]) > 0
    restored = cfg.load(trained)
    inference = dataclasses.replace(obs, cora_object_mask=None)
    active = nnx.jit(lambda m: m.sample_actions(jax.random.key(74), inference, num_steps=2))(restored)
    off = nnx.jit(lambda m: m.sample_actions(jax.random.key(74), inference, num_steps=2, cora_scale=0.0))(restored)
    assert jnp.isfinite(active).all() and jnp.max(jnp.abs(active - off)) > 0
    with pytest.raises(ValueError, match="requires embedded patch masks"):
        restored.compute_loss(jax.random.key(75), inference, actions)
