"""Persist and verify CORA semantics that cannot be inferred from kernel shape."""

import dataclasses
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method_spec(model_config):
    # Preserve the field names and values used by the original training checkpoints.
    spec = {
        "method": "CORA-24",
        "version": 1,
        "pi05": model_config.pi05,
        "action_horizon": model_config.action_horizon,
        "adapter": {**dataclasses.asdict(model_config.cora_adapter), "cora": True, "grounding_mode": "conditional"},
        "mass_preserving": True,
        "head_reduction": "pooled_shared_softmax_mass",
        "flow_to_adapter": True,
        "route_to_backbone": False,
        "joint_pixel_augmentation": True,
    }
    if getattr(model_config, "cora_patch_targets", False):
        spec.update(
            {
                "version": 2,
                "target_representation": "embedded_row_major_16x16_siglip_patch",
                "joint_pixel_augmentation": False,
            }
        )
    return json.loads(json.dumps(spec))


def label_provenance(data_config):
    """Record the revision and validated patch labels used for training."""
    if data_config.cora_label_report is not None:
        report_path = Path(data_config.cora_label_report)
        payload = json.loads(report_path.read_text())
        required = {
            "schema": "guidedvla-libero-validation-v1",
            "status": "PASS",
            "repository": "ybwowen/libero",
            "revision": "477f79595e4bc55829706fc655419523ae1da3b9",
        }
        if any(payload.get(key) != value for key, value in required.items()):
            raise ValueError("embedded CORA label report is not an accepted GuidedVLA audit")
        if not payload.get("all_lfs_sha256_verified"):
            raise ValueError("embedded CORA label report did not verify every LFS object")
        return {
            "labels_report_sha256": file_sha256(report_path),
            "annotation_source": {
                "kind": "dataset_embedded_patch_masks",
                "repository": payload["repository"],
                "revision": payload["revision"],
                "fields": [
                    "agentview_attention_object_mask",
                    "wrist_attention_object_mask",
                ],
            },
        }
    raise ValueError("CORA training requires embedded-label provenance")


def verify_checkpoint(checkpoint_dir, model_config, *, label_report=None):
    marker = Path(checkpoint_dir) / "assets/cora_protocol.json"
    adapter = getattr(model_config, "cora_adapter", None)
    cora = bool(getattr(adapter, "enabled", False))
    if marker.is_file():
        provenance = json.loads(marker.read_text())
        if not cora or provenance["method_spec"] != method_spec(model_config):
            raise ValueError("CORA checkpoint/config semantics mismatch; kernel shape is insufficient")
        if label_report is not None and provenance.get("labels_report_sha256") != file_sha256(Path(label_report)):
            raise ValueError("CORA resume embedded-label report mismatch; cannot silently change supervision")
    elif cora:
        raise ValueError("CORA inference/resume requires assets/cora_protocol.json")
