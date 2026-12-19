"""Public imports and command lines used by existing AfterImage and OpenPI runs."""

import sys

import pytest

from afterimage import Config
from afterimage import adapter
from afterimage import attention
from afterimage import integration
from afterimage import losses
from afterimage import masks
from afterimage import provenance
from configs import get_cora_configs
from configs import pi0
from configs import pi05
from openpi.cora import Config as LegacyConfig
from openpi.cora import adapter as legacy_adapter
from openpi.cora import attention as legacy_attention
from openpi.cora import integration as legacy_integration
from openpi.cora import losses as legacy_losses
from openpi.cora import masks as legacy_masks
from openpi.cora import provenance as legacy_provenance
from openpi.models import cora
from openpi.models import cora_adapter
from openpi.policies import cora_masks
from openpi.policies import cora_patch_masks
from openpi.training import config
from openpi.training import cora_configs
from openpi.training import cora_provenance
from openpi.training.configs import afterimage as legacy_recipes

PAPER_RECIPES = ("pi0_stock", "pi0_cora", "pi05_stock", "pi05_cora")


def test_legacy_imports_reuse_the_same_implementation():
    assert LegacyConfig is Config
    assert legacy_adapter.image_logit_delta is adapter.image_logit_delta
    assert legacy_attention.add_image_delta is attention.add_image_delta
    assert legacy_integration.apply_cora is integration.apply_cora
    assert legacy_losses.route_statistics is losses.route_statistics
    assert legacy_masks.libero_patch_masks is masks.libero_patch_masks
    assert legacy_provenance.method_spec is provenance.method_spec
    assert cora_adapter.Config is Config
    assert cora_adapter.image_logit_delta is adapter.image_logit_delta
    assert cora_adapter.add_image_delta is attention.add_image_delta
    assert cora.preserve_image_mass is attention.preserve_image_mass
    assert cora_adapter.grounding_loss is losses.route_statistics
    assert cora.route_statistics is losses.route_statistics
    assert cora_masks.libero_pixel_masks is masks.libero_pixel_masks
    assert cora_patch_masks.libero_patch_masks is masks.libero_patch_masks
    assert cora_provenance.verify_checkpoint is provenance.verify_checkpoint
    assert cora_configs.get_cora_configs is get_cora_configs
    assert legacy_recipes.get_cora_configs is get_cora_configs


def test_backbone_recipes_preserve_their_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("AFTERIMAGE_DATA", str(tmp_path))
    for name, module in (("pi0", pi0), ("pi05", pi05)):
        path = str(tmp_path / name / "params")
        monkeypatch.setenv(f"AFTERIMAGE_{name.upper()}_PARAMS", path)
        stock, cora_recipe = module.get_configs()
        assert stock.name == f"{name}_stock"
        assert cora_recipe.name == f"{name}_cora"
        for recipe in (stock, cora_recipe):
            assert recipe.data.root == tmp_path
            assert recipe.weight_loader.params_path == path
            assert isinstance(recipe.model.cora_adapter, Config)
            assert recipe.model.cora_adapter.action_query_offset == (1 if name == "pi0" else 0)
            assert recipe.data.extra_delta_transform == (name == "pi0")


def test_training_help_lists_only_paper_recipes(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train.py", "--help"])
    with pytest.raises(SystemExit) as result:
        config.cli()
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    for name in PAPER_RECIPES:
        assert name in help_text
    assert "pi0_aloha" not in help_text
    assert "debug" not in help_text


@pytest.mark.parametrize("name", [*PAPER_RECIPES, "debug", "pi0_aloha_sim"])
def test_training_accepts_existing_commands(monkeypatch, name):
    monkeypatch.setattr(sys, "argv", ["train.py", name, "--exp-name", "trial"])
    parsed = config.cli()
    assert parsed.name == config.get_config(name).name == name
    assert parsed.exp_name == "trial"
