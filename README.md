# Rebuilt code scaffold for the uploaded MobiHoc paper

This is a **from-scratch reconstruction**, not the lost original repository.
It mirrors the paper's optimization structure, variables, and experiment workflow:

- Stage-1 local processing, including partial HE cost modeling
- Uplink/downlink FDMA transmission with jammer interference
- Stable-diffusion inference-step utility and latency fitting
- AO-style optimization over `(lambda, g, p)` and `(B, P, S)`
- Baselines used in the paper: fair, random, optimize-one-block-only, proposed AO
- Plot scripts for the main system curves, jamming curve, and leakage proxy

## What is faithful to the paper

The simulator follows the equations and modeling assumptions in the uploaded paper, including:

- `D_s1.2`, `D_s1.3`, `T_s1.3`, `E_s1.3`, uplink/downlink rates, and the global objective
- `U_Q(S_n) = 1 - exp(-C3 * S_n)`
- `H1(lambda) = C4 * (lambda + C5)^2`
- `U_S(lambda) = C6 * lambda + C7`
- separated fitting of `T_s3(S_n)` and `T_s3(lambda)`

## What still needs calibration

The paper does not provide enough implementation detail to exactly recover the original codebase or figures.
You should expect to edit these files before running your final paper experiments:

- `he_diffusion_edge/config.py` for budgets and default parameters
- `he_diffusion_edge/config.py::PaperConstants` for the fitted constants `C1...C11`
- `he_diffusion_edge/simulator.py` if you want a stronger HE/runtime model
- `he_diffusion_edge/optimizer.py` if you want exact CVX / branch-and-bound / UP-transform behavior

## Quick start

```bash
cd he_diffusion_edge_rebuild
python scripts/run_main_experiments.py
```

The generated figures and JSON files are saved to `results/`.

## Suggested next step

Use this scaffold first to regenerate your paper's existing curves, then layer in the new experiments:

- ablation study
- convergence curve
- scalability vs. number of users
- encrypted-ratio tradeoff
- quality metrics such as CLIP/FID/LPIPS

