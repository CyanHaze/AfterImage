"""Legacy pi0 configuration contract for GuidedVLA CORA."""
# Compact protocol assertions are intentionally grouped for readability.
# ruff: noqa: PT018

import numpy as np

from afterimage.provenance import method_spec
from openpi.policies import libero_policy
from openpi.training import config


def test_registered_pi0_guidedvla_cora_recipe_preserves_legacy_contract():
    base = config.get_config("pi0_stock")
    guided = config.get_config("pi0_cora")
    adapter = guided.model.cora_adapter

    assert guided.lr_schedule == base.lr_schedule and guided.optimizer == base.optimizer
    assert guided.batch_size == 16 and guided.num_workers == 4
    assert guided.num_train_steps == 20_000 and guided.seed == 0 and guided.fsdp_devices == 2
    assert guided.ema_decay is None and guided.save_interval == 10_000 and guided.keep_period == 10_000
    assert not guided.model.pi05 and not guided.model.discrete_state_input
    assert guided.model.action_horizon == 10 and adapter.action_query_offset == 1
    assert adapter.enabled and adapter.grounding_weight == 0.05
    assert adapter.supervised_queries == 5
    assert adapter.layers == (15, 16, 17) and adapter.heads == (0, 1)
    assert adapter.pairs(256) == tuple(range(104, 128))
    assert guided.model.cora_patch_targets and guided.model.disable_spatial_augmentation
    assert guided.data.cora_object_masks
    assert guided.data.cora_label_report is not None
    assert guided.data.repo_id == "guidedvla_libero_pi0_legacy_delta_477f79595e4b"
    assert guided.data.assets.asset_id == guided.data.repo_id
    assert guided.data.image_key == "image" and guided.data.wrist_image_key == "wrist_image"
    assert guided.data.state_key == "state" and guided.data.action_key == "actions"
    assert guided.data.action_sequence_keys == ("actions",) and guided.data.extra_delta_transform
    assert str(guided.weight_loader.params_path).endswith("pi0_base/params")

    observation, _ = guided.model.inputs_spec()
    assert observation.cora_object_mask.shape == (1, 3, 256)
    assert observation.cora_pixel_mask is None

    spec = method_spec(guided.model)
    assert spec["version"] == 2 and not spec["pi05"]
    assert spec["adapter"]["action_query_offset"] == 1


def test_guidedvla_embedded_masks_support_pi0_input_transform():
    raw = libero_policy.make_libero_example()
    front = np.arange(256, dtype=np.float32).reshape(16, 16) / 255
    wrist = np.flip(front, axis=1).copy()
    raw["cora_base_patches"] = front
    raw["cora_wrist_patches"] = wrist

    transformed = libero_policy.LiberoInputs(config.ModelType.PI0)(raw)
    target = transformed["cora_object_mask"]

    assert target.shape == (3, 256) and target.dtype == np.float32
    np.testing.assert_array_equal(target[0], front.reshape(-1))
    np.testing.assert_array_equal(target[1], wrist.reshape(-1))
    np.testing.assert_array_equal(target[2], np.zeros(256, dtype=np.float32))
