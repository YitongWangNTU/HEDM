from dataclasses import dataclass


@dataclass
class UserState:
    tokens: int
    h: int
    w: int
    c: int
    h_ch: float
    h_jam: float
    h_dl: float
    h_dl_jam: float
    p_max: float
    g_max: float
    theta: float
    delta: float
    gamma: int
    y_cipher: float
    z_plain: float


@dataclass
class Allocation:
    bandwidth: float
    steps: int
    p_tx: float
    p_edge_compute: float
    p_edge_down: float
    lam: int
    g_local: float


@dataclass
class UserMetrics:
    D_s11: float
    D_s12: float
    D_s13: float
    D_total: float
    T_s1: float
    T_s2: float
    T_s3: float
    T_s4: float
    E_s1: float
    E_s2: float
    E_s3: float
    E_s4: float
    uplink_rate: float
    downlink_rate: float
    U_q: float
    U_s: float
    objective_contrib: float
    feasible: bool
