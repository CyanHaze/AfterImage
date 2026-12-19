"""Shared LIBERO training settings for the two matched comparisons."""

import os
from pathlib import Path
from typing import Literal

from afterimage import Config as CoraConfig
from openpi.models import pi0_config
from openpi.training import optimizer
from openpi.training import weight_loaders


def matched_pair(
    *,
    backbone: Literal["pi0", "pi05"],
    init: str,
    asset_id: str,
    action_query_offset: int,
    extra_delta_transform: bool,
):
    """Build Stock and CORA with identical data, optimization and initialization."""
    # The OpenPI registry calls this factory after defining its training schemas.
    from openpi.training import config  # noqa: PLC0415

    root = Path(os.environ.get("AFTERIMAGE_DATA", "data/libero")).expanduser()
    params = os.environ.get(f"AFTERIMAGE_{backbone.upper()}_PARAMS", f"gs://openpi-assets/checkpoints/{init}/params")
    recipes = []
    for enabled in (False, True):
        adapter = CoraConfig(
            enabled=enabled,
            action_query_offset=action_query_offset,
            grounding_weight=0.05 if enabled else 0.0,
            supervised_queries=5,
        )
        model = pi0_config.Pi0Config(
            pi05=backbone == "pi05",
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            cora_adapter=adapter,
            disable_spatial_augmentation=True,
            cora_patch_targets=enabled,
        )
        data = config.LeRobotLiberoDataConfig(
            repo_id=asset_id,
            root=root,
            assets=config.AssetsConfig(assets_dir="assets", asset_id=asset_id),
            base_config=config.DataConfig(prompt_from_task=True),
            extra_delta_transform=extra_delta_transform,
            cora_object_masks=enabled,
            cora_label_report=root / "validation.json" if enabled else None,
        )
        recipes.append(
            config.TrainConfig(
                name=f"{backbone}_{'cora' if enabled else 'stock'}",
                model=model,
                data=data,
                batch_size=16,
                num_workers=4,
                lr_schedule=optimizer.CosineDecaySchedule(
                    warmup_steps=10_000,
                    peak_lr=5e-5,
                    decay_steps=1_000_000,
                    decay_lr=5e-5,
                ),
                optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
                ema_decay=None,
                weight_loader=weight_loaders.CheckpointWeightLoader(params),
                freeze_filter=model.get_freeze_filter(),
                seed=0,
                fsdp_devices=2,
                num_train_steps=20_000,
                save_interval=10_000,
                keep_period=10_000,
                wandb_enabled=False,
            )
        )
    return recipes
