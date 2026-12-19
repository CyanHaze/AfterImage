"""Matched AfterImage training recipes for LIBERO."""

from . import pi0
from . import pi05


def get_cora_configs():
    return [*pi0.get_configs(), *pi05.get_configs()]
