import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


from he_diffusion_edge.experiments import run_jamming_curve, run_leakage_curve, sweep_parameter


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    sweep_parameter(out, "total_steps", [100, 150, 200, 250, 300, 350, 400])
    sweep_parameter(out, "total_bandwidth", [10e6, 20e6, 30e6, 40e6, 50e6])
    sweep_parameter(out, "max_user_tx_power", [0.05, 0.1, 0.15, 0.2, 0.25])
    sweep_parameter(out, "total_edge_power", [20, 40, 60, 80, 100])
    sweep_parameter(out, "max_user_cpu", [1.0e9, 1.5e9, 2.0e9, 2.5e9, 3.0e9])
    run_jamming_curve(out)
    run_leakage_curve(out)
    print(f"Saved outputs to {out.resolve()}")