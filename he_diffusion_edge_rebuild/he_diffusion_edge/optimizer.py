from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .models import Allocation
from .simulator import HEDiffusionSystem


def _project_positive(vec: np.ndarray, total: float, floor: float) -> np.ndarray:
    vec = np.maximum(vec, floor)
    s = vec.sum()
    if s <= 0:
        return np.full_like(vec, total / len(vec))
    return vec * (total / s)


class AOOptimizer:
    def __init__(self, system: HEDiffusionSystem):
        self.system = system
        self.cfg: ExperimentConfig = system.cfg
        self.rng = np.random.default_rng(self.cfg.seed + 7)

    def fair_allocation(self) -> List[Allocation]:
        n = self.cfg.num_users
        B = self.cfg.total_bandwidth / n
        S = max(1, int(self.cfg.total_steps / n))
        p_edge = self.cfg.total_edge_power / n
        allocs = []
        for user in self.system.users:
            allocs.append(
                Allocation(
                    bandwidth=B,
                    steps=S,
                    p_tx=user.p_max / 2,
                    p_edge_compute=p_edge * self.cfg.server_compute_split,
                    p_edge_down=p_edge * (1 - self.cfg.server_compute_split),
                    lam=self.cfg.lambda_choices[min(1, len(self.cfg.lambda_choices) - 1)],
                    g_local=min(user.g_max, self.cfg.max_user_cpu),
                )
            )
        return allocs

    def random_allocation(self) -> List[Allocation]:
        n = self.cfg.num_users
        bw = _project_positive(self.rng.random(n), self.cfg.total_bandwidth, 1e5)
        steps_raw = _project_positive(self.rng.random(n), self.cfg.total_steps, 1.0)
        edge_p = _project_positive(self.rng.random(n), self.cfg.total_edge_power, 1e-3)
        allocs = []
        for i, user in enumerate(self.system.users):
            lam = int(self.rng.choice(self.cfg.lambda_choices))
            allocs.append(
                Allocation(
                    bandwidth=float(bw[i]),
                    steps=max(1, int(round(steps_raw[i]))),
                    p_tx=float(self.rng.uniform(0.05, user.p_max)),
                    p_edge_compute=float(edge_p[i] * self.cfg.server_compute_split),
                    p_edge_down=float(edge_p[i] * (1 - self.cfg.server_compute_split)),
                    lam=lam,
                    g_local=float(self.rng.uniform(0.5 * user.g_max, user.g_max)),
                )
            )
        return allocs

    def _update_lambda_g_p(self, allocs: List[Allocation]) -> List[Allocation]:
        new_allocs = []
        for user, alloc in zip(self.system.users, allocs):
            best = None
            best_val = float("inf")
            for lam in self.cfg.lambda_choices:
                cand = replace(alloc, lam=int(lam), g_local=user.g_max)
                # Search minimal feasible uplink power on a grid.
                p_grid = np.linspace(max(1e-3, 0.05 * user.p_max), user.p_max, 20)
                for p in p_grid:
                    cand2 = replace(cand, p_tx=float(p))
                    val = self.system.evaluate_user(user, cand2).objective_contrib
                    if val < best_val:
                        best = cand2
                        best_val = val
            new_allocs.append(best if best is not None else alloc)
        return new_allocs

    def _update_BPS(self, allocs: List[Allocation]) -> List[Allocation]:
        n = self.cfg.num_users
        importance = []
        for user, alloc in zip(self.system.users, allocs):
            quality_gain = user.theta * (1.0 - np.exp(-self.system.const.C3 * max(alloc.steps, 1)))
            sec_penalty = user.delta * self.system.U_s(alloc.lam)
            ch_gain = user.h_ch + user.h_dl
            importance.append(quality_gain + 0.1 * ch_gain - 0.01 * sec_penalty)
        importance = np.asarray(importance)
        importance = importance - importance.min() + 1e-3
        bw = _project_positive(importance, self.cfg.total_bandwidth, 1e5)
        edge_p = _project_positive(importance, self.cfg.total_edge_power, 1e-3)
        steps_vec = _project_positive(importance, self.cfg.total_steps, 1.0)

        new_allocs = []
        for i, alloc in enumerate(allocs):
            new_allocs.append(
                replace(
                    alloc,
                    bandwidth=float(bw[i]),
                    steps=max(1, int(round(steps_vec[i]))),
                    p_edge_compute=float(edge_p[i] * self.cfg.server_compute_split),
                    p_edge_down=float(edge_p[i] * (1 - self.cfg.server_compute_split)),
                )
            )
        return new_allocs

    def optimize(self, mode: str = "full") -> Tuple[List[Allocation], Dict[str, object]]:
        if mode == "fair":
            allocs = self.fair_allocation()
            return allocs, self.system.evaluate_system(allocs)
        if mode == "random":
            best_state = None
            best_eval = None
            for _ in range(self.cfg.random_trials):
                cand = self.random_allocation()
                ev = self.system.evaluate_system(cand)
                if best_eval is None or ev["objective"] < best_eval["objective"]:
                    best_state, best_eval = cand, ev
            return best_state, best_eval

        allocs = self.fair_allocation()
        history = []
        for _ in range(self.cfg.ao_iterations):
            if mode in {"full", "lambda_gp_only"}:
                allocs = self._update_lambda_g_p(allocs)
            if mode in {"full", "bps_only"}:
                allocs = self._update_BPS(allocs)
            history.append(self.system.evaluate_system(allocs)["objective"])
        result = self.system.evaluate_system(allocs)
        result["history"] = history
        return allocs, result
