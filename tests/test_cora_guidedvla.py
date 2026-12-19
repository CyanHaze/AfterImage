"""GuidedVLA embedded patch-label contract for CORA."""
# Compact protocol assertions are intentionally grouped for readability.
# ruff: noqa: PT018

import dataclasses
import json
import types

import jax
import numpy as np
import pytest

from afterimage import Config as CoraConfig
from afterimage.provenance import file_sha256
from afterimage.provenance import label_provenance
from afterimage.provenance import method_spec
from afterimage.provenance import verify_checkpoint
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.policies import libero_policy
from openpi.training import config


def _validation_report():
    return {
        "schema": "guidedvla-libero-validation-v1",
        "status": "PASS",
        "repository": "ybwowen/libero",
        "revision": "477f79595e4bc55829706fc655419523ae1da3b9",
        "all_lfs_sha256_verified": True,
    }


def test_registered_guidedvla_cora_recipe_is_matched_and_explicit():
    base = config.get_config("pi05_stock")
    guided = config.get_config("pi05_cora")
    adapter = guided.model.cora_adapter

    assert guided.lr_schedule == base.lr_schedule and guided.optimizer == base.optimizer
    assert guided.batch_size == 16 and guided.num_workers == 4
    assert guided.num_train_steps == 20_000 and guided.seed == 0 and guided.fsdp_devices == 2
    assert guided.ema_decay is None and guided.save_interval == 10_000 and guided.keep_period == 10_000
    assert adapter.grounding_weight == 0.05 and adapter.supervised_queries == 5
    assert adapter.layers == (15, 16, 17) and adapter.heads == (0, 1)
    assert adapter.pairs(256) == tuple(range(104, 128))
    assert guided.model.cora_patch_targets and guided.model.disable_spatial_augmentation
    assert guided.data.cora_object_masks
    assert guided.data.cora_label_report is not None
    assert guided.data.image_key == "image" and guided.data.wrist_image_key == "wrist_image"
    assert guided.data.state_key == "state" and guided.data.action_key == "actions"
    assert guided.data.action_sequence_keys == ("actions",) and not guided.data.extra_delta_transform

    observation, _ = guided.model.inputs_spec()
    assert observation.cora_object_mask.shape == (1, 3, 256)
    assert observation.cora_pixel_mask is None


def test_patch_targets_require_supervised_cora_and_no_spatial_augmentation():
    adapter = CoraConfig(enabled=True, grounding_weight=0.05)
    with pytest.raises(ValueError, match="disable_spatial_augmentation"):
        pi0_config.Pi0Config(pi05=True, cora_adapter=adapter, cora_patch_targets=True)
    with pytest.raises(ValueError, match="requires supervised CORA"):
        pi0_config.Pi0Config(pi05=True, cora_patch_targets=True, disable_spatial_augmentation=True)


def test_guidedvla_masks_are_strict_row_major_patch_targets():
    raw = libero_policy.make_libero_example()
    front = np.arange(256, dtype=np.float32).reshape(16, 16) / 255
    wrist = np.flip(front, axis=1).copy()
    raw["cora_base_patches"] = front
    raw["cora_wrist_patches"] = wrist
    transformed = libero_policy.LiberoInputs(config.ModelType.PI05)(raw)
    target = transformed["cora_object_mask"]
    assert target.shape == (3, 256) and target.dtype == np.float32
    np.testing.assert_array_equal(target[0], front.reshape(-1))
    np.testing.assert_array_equal(target[1], wrist.reshape(-1))
    np.testing.assert_array_equal(target[2], np.zeros(256, dtype=np.float32))

    for replacement in (np.zeros((15, 16), np.float32), np.full((16, 16), np.nan), np.full((16, 16), 1.1)):
        with pytest.raises(ValueError, match=r"CORA|expected"):
            libero_policy.LiberoInputs(config.ModelType.PI05)({**raw, "cora_base_patches": replacement})
    missing = dict(raw)
    del missing["cora_wrist_patches"]
    with pytest.raises(ValueError, match="both CORA"):
        libero_policy.LiberoInputs(config.ModelType.PI05)(missing)


def test_cora_patch_mode_cannot_silently_fall_back_to_flow_only():
    adapter = CoraConfig(enabled=True, grounding_weight=0.05)
    model = types.SimpleNamespace(cora_adapter=adapter, cora_patch_targets=True)
    observation, actions = pi0_config.Pi0Config(pi05=True).fake_obs(), pi0_config.Pi0Config(pi05=True).fake_act()
    with pytest.raises(ValueError, match="requires embedded patch masks only"):
        pi0.Pi0.compute_loss_components(model, jax.random.key(0), observation, actions)
    pixels = np.zeros((1, 3, 224, 224), np.float32)
    patches = np.zeros((1, 3, 256), np.float32)
    observation = dataclasses.replace(observation, cora_object_mask=patches, cora_pixel_mask=pixels)
    with pytest.raises(ValueError, match="requires embedded patch masks only"):
        pi0.Pi0.compute_loss_components(model, jax.random.key(0), observation, actions)


def test_embedded_label_provenance_and_resume_guard(tmp_path):
    report = tmp_path / "guidedvla_validation.json"
    report.write_text(json.dumps(_validation_report()))
    data = types.SimpleNamespace(cora_label_report=report)
    provenance = label_provenance(data)
    assert provenance["labels_report_sha256"] == file_sha256(report)
    assert provenance["annotation_source"]["revision"] == _validation_report()["revision"]

    model = config.get_config("pi05_cora").model
    spec = method_spec(model)
    assert spec["version"] == 2
    assert spec["target_representation"] == "embedded_row_major_16x16_siglip_patch"
    assert not spec["joint_pixel_augmentation"]
    marker = tmp_path / "checkpoint/assets"
    marker.mkdir(parents=True)
    (marker / "cora_protocol.json").write_text(
        json.dumps({"method_spec": spec, "labels_report_sha256": file_sha256(report)})
    )
    verify_checkpoint(tmp_path / "checkpoint", model, label_report=report)
    report.write_text(json.dumps({**_validation_report(), "frames": 1}))
    with pytest.raises(ValueError, match="embedded-label report mismatch"):
        verify_checkpoint(tmp_path / "checkpoint", model, label_report=report)


def test_invalid_embedded_label_report_is_rejected(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({**_validation_report(), "status": "FAIL"}))
    data = types.SimpleNamespace(cora_label_report=report)
    with pytest.raises(ValueError, match="not an accepted GuidedVLA audit"):
        label_provenance(data)
