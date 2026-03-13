from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt
import numpy as np

from .config import ExperimentConfig, PaperConstants
from .optimizer import AOOptimizer
from .simulator import HEDiffusionSystem


def _save_json(path: Path, data: Dict):
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def run_single_setting(cfg: ExperimentConfig, const: PaperConstants, mode: str) -> Dict:
    system = HEDiffusionSystem(cfg, const)
    opt = AOOptimizer(system)
    _, result = opt.optimize(mode=mode)
    return result


BASELINES = {
    "Fair Resource Allocation": "fair",
    "Random Resource Allocation": "random",
    "Optimize (lambda,g,p) Only": "lambda_gp_only",
    "Optimize (B,P,S) Only": "bps_only",
    "Proposed AO": "full",
}


def sweep_parameter(output_dir: str | Path, parameter: str, values: Iterable[float | int]):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    const = PaperConstants()
    curves = {name: [] for name in BASELINES}
    xvals = []

    for val in values:
        cfg = ExperimentConfig()
        setattr(cfg, parameter, val)
        xvals.append(val)
        for name, mode in BASELINES.items():
            res = run_single_setting(cfg, const, mode)
            curves[name].append(res["objective"])

    plt.figure(figsize=(7, 4.5))
    for name, ys in curves.items():
        plt.plot(xvals, ys, marker="o", label=name)
    plt.xlabel(parameter)
    plt.ylabel("Objective Function Value")
    plt.legend(fontsize=8)
    plt.tight_layout()
    fig_path = output_dir / f"sweep_{parameter}.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    _save_json(output_dir / f"sweep_{parameter}.json", {"x": xvals, "curves": curves})
    return fig_path


def run_jamming_curve(output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    const = PaperConstants()
    system = HEDiffusionSystem(cfg, const)
    xs, ys = system.successful_jamming_probability(np.linspace(0.01, 0.2, 15))
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Jammer Power")
    plt.ylabel("Successful Jamming Probability")
    plt.tight_layout()
    fig_path = output_dir / "jamming_probability.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()
    _save_json(output_dir / "jamming_probability.json", {"jammer_power": xs.tolist(), "probability": ys.tolist()})
    return fig_path


def run_leakage_curve(output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    const = PaperConstants()
    system = HEDiffusionSystem(cfg, const)
    xs, ys = system.leakage_proxy(np.linspace(0.0, 1.0, 21))
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Encrypted Ratio")
    plt.ylabel("Leakage Proxy (lower is better)")
    plt.tight_layout()
    fig_path = output_dir / "leakage_proxy.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()
    _save_json(output_dir / "leakage_proxy.json", {"encrypted_ratio": xs.tolist(), "leakage": ys.tolist()})
    return fig_path
