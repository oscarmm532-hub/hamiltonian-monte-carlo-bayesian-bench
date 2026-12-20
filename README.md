# Hamiltonian Monte Carlo (HMC) vs. Random-Walk Metropolis-Hastings Benchmark

A from-scratch computational statistics and Bayesian inference engine built with **Python**, **NumPy**, **Pandas**, and **Matplotlib** that implements **Hamiltonian Monte Carlo (HMC)** with a reversible symplectic **Leapfrog integrator** and benchmarks its mixing efficiency against **Random-Walk Metropolis-Hastings (RWMH)** on a curved 2D Rosenbrock/Banana posterior via **Effective Sample Size (ESS)**, **autocorrelation decay**, and **Gelman-Rubin ($\hat{R}$) convergence diagnostics**.

## Modular HMC Sampling & Diagnostics Architecture
```mermaid
flowchart LR
    A["Curved Banana Target<br/>Analytical log p(θ) & ∇log p(θ)"] --> B["Momentum Sampling<br/>p ~ N(0, I)"]
    B --> C["Symplectic Leapfrog (L = 18)<br/>Hamiltonian Energy Conservation"]
    C --> D["Metropolis Accept/Reject<br/>4 Parallel Chains & Burn-In"]
    D --> E["MCMC Diagnostics Report<br/>ESS • ACF(k) • Gelman-Rubin R̂"]
```

## Posterior Exploration, Autocorrelation & ESS Report
<img width="524" height="160" alt="image" src="https://github.com/user-attachments/assets/55c96908-f08f-47ea-b813-3b68e7312b39" />

## Project Structure
* `src/hmc_sampler.py` — Implements the high-curvature 2D Banana/Rosenbrock target distribution with analytical gradients, the reversible **Leapfrog** symplectic integrator, **Hamiltonian Monte Carlo (HMC)** with energy-drift tracking, and the isotropic Gaussian **RWMH** baseline.
* `src/mcmc_diagnostics_bench.py` — Runs 4 parallel chains for both samplers after burn-in, computes sample autocorrelation (`ACF(k)`), **Effective Sample Size (ESS)**, **ESS/sec**, and **Gelman-Rubin ($\hat{R}$)** diagnostics, and exports `hmc_vs_rwmh_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Gradient-Guided Exploration:** Leverages analytical gradients of the log-posterior to follow curved high-density ridges instead of stalling in random-walk diffusive behavior.
* **Symplectic Volume Preservation:** Uses the time-reversible Leapfrog integrator with momentum negation to maintain near-constant Hamiltonian energy and high acceptance rates.
* **Multi-Chain Convergence Auditing:** Quantifies chain mixing objectively via lag-by-lag autocorrelation decay, ESS, and between-/within-chain variance ratios ($\hat{R}$).

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/hamiltonian-monte-carlo-bayesian-bench.git](https://github.com/oscarmm532-hub/hamiltonian-monte-carlo-bayesian-bench.git)
cd hamiltonian-monte-carlo-bayesian-bench
pip install -r requirements.txt
python src/mcmc_diagnostics_bench.py
```


