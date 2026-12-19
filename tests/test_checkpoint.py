"""Test stock initialization, trainable parameters, and checkpoint metadata."""

import json
import types

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from afterimage import Config as CoraConfig
from afterimage.provenance import verify_checkpoint
from openpi.models import model as model_lib
from openpi.models import pi0_config
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import utils
from openpi.training import weight_loaders
from scripts.prepare_libero import REPOSITORY
from scripts.prepare_libero import REVISION


def test_freeze_filter_and_checkpoint_missing_only_adapter(monkeypatch):
    cfg = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        cora_adapter=CoraConfig(enabled=True),
    )
    freeze = nnx.filterlib.to_predicate(cfg.get_freeze_filter())
    assert not freeze(("PaliGemma", "llm", "low24_kernel"), nnx.Param(jnp.ones(1)))
    assert freeze(("PaliGemma", "llm", "layers", "attn", "q_einsum_1", "w"), nnx.Param(jnp.ones(1)))
    assert not freeze(("PaliGemma", "llm", "layers", "attn", "q_einsum_1", "lora_a"), nnx.Param(jnp.ones(1)))
    reference = {"llm": {"stock": np.ones(3), "low24_kernel": np.zeros((3, 2, 1024, 48), np.float32)}}
    loaded = {"llm": {"stock": np.arange(3)}}
    monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda p: p)
    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: loaded)
    result = weight_loaders.CheckpointWeightLoader("unused").load(reference)
    np.testing.assert_array_equal(result["llm"]["low24_kernel"], 0)
    np.testing.assert_array_equal(result["llm"]["stock"], np.arange(3))
    loaded["llm"]["low24_kernel"] = np.ones((1, 2, 1024, 48), np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        weight_loaders.CheckpointWeightLoader("unused").load(reference)
    loaded["llm"]["low24_kernel"] = np.ones((3, 2, 1024, 48), np.float32)
    result = weight_loaders.CheckpointWeightLoader("unused").load(reference)
    np.testing.assert_array_equal(result["llm"]["low24_kernel"], 1)


def test_checkpoint_disk_assets_and_restore(tmp_path):
    report = tmp_path / "validation.json"
    report.write_text(
        json.dumps(
            {
                "schema": "guidedvla-libero-validation-v1",
                "status": "PASS",
                "repository": REPOSITORY,
                "revision": REVISION,
                "all_lfs_sha256_verified": True,
            }
        )
    )
    cfg = config.get_config("pi05_cora").model
    loader = types.SimpleNamespace(
        data_config=lambda: types.SimpleNamespace(norm_stats=None, asset_id=None, cora_label_report=report)
    )
    graph, params = nnx.split(nnx.Linear(2, 3, rngs=nnx.Rngs(0)))
    tx = optax.adam(1e-3)
    state = utils.TrainState(
        step=jnp.array(1), params=params, model_def=graph, tx=tx, opt_state=tx.init(params), ema_decay=None
    )
    manager, resumed = checkpoints.initialize_checkpoint_dir(
        tmp_path / "checkpoints", keep_period=10000, overwrite=False, resume=False
    )
    assert not resumed
    try:
        checkpoints.save_state(manager, state, loader, 1, model_config=cfg)
        manager.wait_until_finished()
        verify_checkpoint(tmp_path / "checkpoints/1", cfg, label_report=report)
        with pytest.raises(ValueError, match="semantics mismatch"):
            verify_checkpoint(tmp_path / "checkpoints/1", config.get_config("pi0_cora").model)
        restored = checkpoints.restore_state(manager, state, loader, step=1)
        for expected, actual in zip(jax.tree.leaves(state.params), jax.tree.leaves(restored.params), strict=True):
            np.testing.assert_array_equal(expected, actual)
        assert int(restored.step) == 1
    finally:
        manager.close()
