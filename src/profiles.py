from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from .paths import ROOT


@dataclass(frozen=True)
class Profile:
    name: str
    family: str
    model: str = "deit_tiny"
    weight_bits: int = 2
    activation_bits: int = 3
    steps: int = 20_000
    calibration_size: int = 128
    optimization_size: int = 1024
    optimization_batch: int | None = None
    calibration_batch: int | None = None
    gate_size: int = 256
    seed: int = 3407
    sampling: str = "classwise"
    calibration_sampling: str = "global"
    quantizer: str = "uniform"
    reparam: str = "default"
    curvature: str = "lsvit"
    alpha: float = 0.5
    beta: float = 0.0
    lam: float = 0.3
    ramp: int = 2000
    analysis: Literal["reconstruct", "gate", "attention", "oracle"] = "reconstruct"
    fixed_split: float | None = None
    intervention: str | None = None
    baseline: str | None = None
    secondary_baseline: str | None = None
    gate_from: str | None = None

    @property
    def precision(self) -> str:
        return f"w{self.weight_bits}a{self.activation_bits}"

    @property
    def reparam_mode(self) -> str:
        if self.reparam != "default":
            return self.reparam
        return "mean" if self.weight_bits == self.activation_bits else "none"


def load():
    configs = json.loads((ROOT / "configs/experiments.json").read_text())
    profiles = {key: Profile(name=key, **value) for key, value in configs.items()}
    for key, p in profiles.items():
        for ref in (p.baseline, p.secondary_baseline, p.gate_from):
            if ref and ref not in profiles:
                raise ValueError(f"Missing dependency {ref} for {key}")
    return profiles


PROFILES = load()
