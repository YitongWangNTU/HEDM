from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PaperConstants:
    # Utility / fitting constants from the paper are abstract (C1...C11).
    # These defaults are intentionally editable so the user can calibrate them.
    C1: float = 1024.0
    C2: float = 0.25
    C3: float = 0.08
    C4: float = 2.0e-9
    C5: float = 128.0
    C6: float = 1.0e-4
    C7: float = 0.0
    C8: float = 1.0
    C9: float = 0.0
    C10: float = 2.0e-5
    C11: float = 0.02
    delta_t: float = 0.03
    coeff_modulus_bits: Tuple[int, ...] = (60, 40, 40, 60)


@dataclass
class ExperimentConfig:
    num_users: int = 10
    seed: int = 42
    total_bandwidth: float = 40e6
    total_steps: int = 200
    total_edge_power: float = 80.0
    max_user_tx_power: float = 0.2
    max_user_cpu: float = 2.5e9
    max_latency: float = 10.0
    min_uplink_rate: float = 2.0
    min_downlink_rate: float = 2.0
    lambda_choices: List[int] = field(default_factory=lambda: [2**13, 2**14, 2**15])
    theta: float = 1.0
    delta: float = 1.0
    omega1: float = 1.0
    omega2: float = 1.0
    noise_psd: float = 1e-17
    jammer_power_uplink: float = 0.05
    jammer_power_downlink: float = 0.05
    image_shape: Tuple[int, int, int] = (512, 512, 3)
    latent_shape: Tuple[int, int, int] = (64, 64, 4)
    float_bits: int = 16
    latent_bits: int = 16
    encrypted_params_ratio: float = 0.5
    output_ciphertext_base: float = 4e6
    output_ciphertext_per_lambda: float = 128.0
    he_param_size_bits: float = 16.0
    power_efficiency_k: float = 1e-28
    default_local_text_time: float = 0.03190
    default_local_latent_time: float = 0.00670
    default_local_encrypt_time_ref: float = 0.05832
    server_compute_split: float = 0.5
    ao_iterations: int = 12
    random_trials: int = 150
