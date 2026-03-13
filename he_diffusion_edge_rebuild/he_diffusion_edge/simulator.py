import math
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig, PaperConstants
from .models import Allocation, UserMetrics, UserState


class HEDiffusionSystem:
    def __init__(self, cfg: ExperimentConfig, const: PaperConstants):
        self.cfg = cfg
        self.const = const
        self.rng = np.random.default_rng(cfg.seed)
        self.users = self._make_users(cfg.num_users)

    def _make_users(self, n: int) -> List[UserState]:
        users = []
        h, w, c = self.cfg.image_shape
        for _ in range(n):
            tokens = int(self.rng.integers(12, 45))
            h_ch = float(self.rng.uniform(2e-5, 1.5e-4))
            h_jam = float(self.rng.uniform(2e-5, 1.2e-4))
            h_dl = float(self.rng.uniform(2e-5, 1.5e-4))
            h_dl_jam = float(self.rng.uniform(2e-5, 1.2e-4))
            theta = float(self.rng.uniform(0.8, 1.2))
            delta = float(self.rng.uniform(0.8, 1.2))
            gamma = int(np.prod(self.cfg.latent_shape) * self.cfg.encrypted_params_ratio)
            z_plain = float(np.prod(self.cfg.latent_shape) * (1.0 - self.cfg.encrypted_params_ratio) * self.cfg.latent_bits)
            y_cipher = self.cfg.he_param_size_bits
            users.append(
                UserState(
                    tokens=tokens,
                    h=h,
                    w=w,
                    c=c,
                    h_ch=h_ch,
                    h_jam=h_jam,
                    h_dl=h_dl,
                    h_dl_jam=h_dl_jam,
                    p_max=self.cfg.max_user_tx_power,
                    g_max=self.cfg.max_user_cpu,
                    theta=theta,
                    delta=delta,
                    gamma=gamma,
                    y_cipher=y_cipher,
                    z_plain=z_plain,
                )
            )
        return users

    def H1(self, lam: int) -> float:
        return self.const.C4 * (lam + self.const.C5) ** 2

    def U_s(self, lam: int) -> float:
        return self.const.C6 * lam + self.const.C7

    def d_out(self, lam: int) -> float:
        return self.cfg.output_ciphertext_base + self.cfg.output_ciphertext_per_lambda * lam

    def T_s3_steps(self, steps: int) -> float:
        return self.const.C8 * steps * self.const.delta_t + self.const.C9

    def T_s3_lambda(self, lam: int) -> float:
        return self.const.C10 * lam + self.const.C11

    def quality(self, steps: int) -> float:
        return 1.0 - math.exp(-steps * self.const.C3)

    def D_s11(self, user: UserState) -> float:
        return self.const.C1 * user.tokens * self.cfg.float_bits

    def D_s12(self, user: UserState) -> float:
        return self.const.C2 * user.h * user.w * user.c * self.cfg.latent_bits

    def D_s13(self, user: UserState, lam: int) -> float:
        return self.H1(lam) * user.y_cipher * user.gamma + user.z_plain

    def uplink_rate(self, user: UserState, bandwidth: float, p_tx: float, jammer_power: float | None = None) -> float:
        jammer_power = self.cfg.jammer_power_uplink if jammer_power is None else jammer_power
        denom = self.cfg.noise_psd * bandwidth + jammer_power * (user.h_jam ** 2)
        snr = p_tx * (user.h_ch ** 2) / max(denom, 1e-18)
        return bandwidth * math.log2(1.0 + snr)

    def downlink_rate(self, user: UserState, bandwidth: float, p_down: float, jammer_power: float | None = None) -> float:
        jammer_power = self.cfg.jammer_power_downlink if jammer_power is None else jammer_power
        denom = self.cfg.noise_psd * bandwidth + jammer_power * (user.h_dl_jam ** 2)
        snr = p_down * (user.h_dl ** 2) / max(denom, 1e-18)
        return bandwidth * math.log2(1.0 + snr)

    def evaluate_user(self, user: UserState, alloc: Allocation) -> UserMetrics:
        D11 = self.D_s11(user)
        D12 = self.D_s12(user)
        D13 = self.D_s13(user, alloc.lam)
        D_total = D11 + D12 + D13

        T_s13 = self.H1(alloc.lam) * user.y_cipher * user.gamma / max(alloc.g_local, 1.0)
        T_s1 = max(self.cfg.default_local_text_time, self.cfg.default_local_latent_time, T_s13)
        E_s1 = self.cfg.power_efficiency_k * self.H1(alloc.lam) * user.y_cipher * user.gamma * (alloc.g_local ** 2)

        uplink_rate = self.uplink_rate(user, alloc.bandwidth, alloc.p_tx)
        T_s2 = D_total / max(uplink_rate, 1e-9)
        E_s2 = alloc.p_tx * T_s2

        T_s3 = self.T_s3_steps(alloc.steps) + self.T_s3_lambda(alloc.lam) / max(alloc.p_edge_compute, 1e-6)
        E_s3 = alloc.p_edge_compute * T_s3

        downlink_rate = self.downlink_rate(user, alloc.bandwidth, alloc.p_edge_down)
        T_s4 = self.d_out(alloc.lam) / max(downlink_rate, 1e-9)
        E_s4 = alloc.p_edge_down * T_s4

        U_q = self.quality(alloc.steps)
        U_s = self.U_s(alloc.lam)
        total_latency = T_s1 + T_s2 + T_s3 + T_s4
        feasible = (
            uplink_rate / max(alloc.bandwidth, 1.0) >= self.cfg.min_uplink_rate
            and downlink_rate / max(alloc.bandwidth, 1.0) >= self.cfg.min_downlink_rate
            and total_latency <= self.cfg.max_latency
            and alloc.p_tx <= user.p_max + 1e-12
            and alloc.g_local <= user.g_max + 1e-12
        )
        penalty = 1e9 if not feasible else 0.0
        objective = E_s1 + E_s2 + E_s3 + E_s4 - self.cfg.omega1 * user.theta * U_q - self.cfg.omega2 * user.delta * U_s + penalty

        return UserMetrics(
            D_s11=D11,
            D_s12=D12,
            D_s13=D13,
            D_total=D_total,
            T_s1=T_s1,
            T_s2=T_s2,
            T_s3=T_s3,
            T_s4=T_s4,
            E_s1=E_s1,
            E_s2=E_s2,
            E_s3=E_s3,
            E_s4=E_s4,
            uplink_rate=uplink_rate,
            downlink_rate=downlink_rate,
            U_q=U_q,
            U_s=U_s,
            objective_contrib=objective,
            feasible=feasible,
        )

    def evaluate_system(self, allocations: List[Allocation]) -> Dict[str, object]:
        metrics = [self.evaluate_user(u, a) for u, a in zip(self.users, allocations)]
        feasible = all(m.feasible for m in metrics)
        total_obj = float(sum(m.objective_contrib for m in metrics))
        total_energy = float(sum(m.E_s1 + m.E_s2 + m.E_s3 + m.E_s4 for m in metrics))
        avg_latency = float(np.mean([m.T_s1 + m.T_s2 + m.T_s3 + m.T_s4 for m in metrics]))
        return {
            "objective": total_obj,
            "feasible": feasible,
            "total_energy": total_energy,
            "avg_latency": avg_latency,
            "user_metrics": metrics,
        }

    def successful_jamming_probability(self, jammer_powers: np.ndarray, bandwidth: float | None = None, p_tx: float | None = None) -> Tuple[np.ndarray, np.ndarray]:
        bandwidth = self.cfg.total_bandwidth / self.cfg.num_users if bandwidth is None else bandwidth
        p_tx = self.cfg.max_user_tx_power if p_tx is None else p_tx
        probs = []
        for jp in jammer_powers:
            ok = 0
            total = 0
            for user in self.users:
                rate = self.uplink_rate(user, bandwidth, p_tx, jammer_power=float(jp))
                ok += int(rate / bandwidth >= self.cfg.min_uplink_rate)
                total += 1
            probs.append(ok / max(total, 1))
        return jammer_powers, np.asarray(probs)

    def leakage_proxy(self, encrypted_ratio_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Reconstruction-friendly monotone proxy because the paper only reports similarity-based leakage,
        # not a full attack implementation.
        leak = np.exp(-4.0 * encrypted_ratio_grid)
        return encrypted_ratio_grid, leak

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": asdict(self.cfg),
            "constants": asdict(self.const),
            "users": [asdict(u) for u in self.users],
        }
