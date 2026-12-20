from hmc_sampler import BananaTarget, sample_hmc, sample_rwmh
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_autocorr(x: np.ndarray, max_lag: int = 40) -> np.ndarray:
  """Calcula la función de autocorrelación muestral normalizada hasta max_lag."""
  x_c = x - np.mean(x)
  var = float(np.dot(x_c, x_c))
  if var <= 1e-12:
    return np.zeros(max_lag + 1)
  acf = np.array([
      1.0 if lag == 0 else float(np.dot(x_c[:-lag], x_c[lag:]) / var)
      for lag in range(max_lag + 1)
  ])
  return acf


def compute_ess(x: np.ndarray, max_lag: int = 120) -> float:
  """Estima Effective Sample Size (ESS) mediante suma de autocorrelaciones positivas."""
  n = len(x)
  acf = compute_autocorr(x, max_lag=min(max_lag, n // 4))
  pos_sum = 0.0
  for k in range(1, len(acf)):
    if acf[k] <= 0.0:
      break
    pos_sum += acf[k]
  return float(n / (1.0 + 2.0 * pos_sum))


def compute_rhat(chains: list[np.ndarray]) -> float:
  """Calcula el diagnóstico de convergencia Gelman-Rubin (R-hat) entre cadenas paralelas."""
  m = len(chains)
  n = len(chains[0])
  chain_means = np.array([np.mean(c) for c in chains])
  chain_vars = np.array([np.var(c, ddof=1) for c in chains])
  w_var = float(np.mean(chain_vars))
  b_var = float(n * np.var(chain_means, ddof=1))
  var_hat = ((n - 1.0) / n) * w_var + (1.0 / n) * b_var
  return float(np.sqrt(var_hat / max(w_var, 1e-12)))


def main():
  target = BananaTarget(b=0.08, sigma_x=3.0)
  n_chains = 4
  n_samples = 3000
  burn_in = 500
  inits = [
      np.array([-2.0, 0.0]),
      np.array([2.5, 1.0]),
      np.array([-1.0, 2.5]),
      np.array([1.2, -1.5]),
  ]

  hmc_runs = [
      sample_hmc(target, q0, n_samples=n_samples, burn_in=burn_in, step_size=0.14, n_leapfrog=18, seed=10 + i)
      for i, q0 in enumerate(inits)
  ]
  rwmh_runs = [
      sample_rwmh(target, q0, n_samples=n_samples, burn_in=burn_in, proposal_std=0.55, seed=20 + i)
      for i, q0 in enumerate(inits)
  ]

  hmc_x_chains = [r["samples"][:, 0] for r in hmc_runs]
  rwmh_x_chains = [r["samples"][:, 0] for r in rwmh_runs]

  summary_df = pd.DataFrame([
      {
          "sampler": "HMC (Leapfrog L=18)",
          "accept_rate_pct": np.mean([r["accept_rate"] for r in hmc_runs]) * 100.0,
          "ess_x": np.mean([compute_ess(c) for c in hmc_x_chains]),
          "ess_per_sec": np.mean([compute_ess(r["samples"][:, 0]) / max(r["elapsed_sec"], 1e-6) for r in hmc_runs]),
          "rhat_x": compute_rhat(hmc_x_chains),
          "avg_time_s": np.mean([r["elapsed_sec"] for r in hmc_runs]),
      },
      {
          "sampler": "RWMH (Gaussian)",
          "accept_rate_pct": np.mean([r["accept_rate"] for r in rwmh_runs]) * 100.0,
          "ess_x": np.mean([compute_ess(c) for c in rwmh_x_chains]),
          "ess_per_sec": np.mean([compute_ess(r["samples"][:, 0]) / max(r["elapsed_sec"], 1e-6) for r in rwmh_runs]),
          "rhat_x": compute_rhat(rwmh_x_chains),
          "avg_time_s": np.mean([r["elapsed_sec"] for r in rwmh_runs]),
      },
  ])

  print("=== Hamiltonian Monte Carlo (HMC) vs. Random-Walk Metropolis-Hastings ===")
  print(summary_df.round(3).to_string(index=False))

  # Curva de contornos de la posterior Banana 2D
  xg = np.linspace(-8.5, 8.5, 160)
  yg = np.linspace(-3.0, 7.5, 160)
  XX, YY = np.meshgrid(xg, yg)
  ZZ = np.exp(
      -0.5 * (XX**2) / (target.sigma_x**2)
      - 0.5 * ((YY - target.b * (XX**2 - target.sigma_x**2)) ** 2)
  )

  fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=150)

  # Panel 1: Exploración de la posterior Banana 2D
  axes[0].contour(XX, YY, ZZ, levels=7, cmap="Greys", alpha=0.55)
  hmc_s = hmc_runs[0]["samples"][:800]
  rw_s = rwmh_runs[0]["samples"][:800]
  axes[0].scatter(rw_s[:, 0], rw_s[:, 1], s=7, alpha=0.38, color="#dc2626", label="RWMH (800 draws)")
  axes[0].scatter(hmc_s[:, 0], hmc_s[:, 1], s=7, alpha=0.45, color="#2563eb", label="HMC (800 draws)")
  axes[0].set_xlabel("Parameter θ₁")
  axes[0].set_ylabel("Parameter θ₂")
  axes[0].set_title("1. Banana Posterior Exploration", fontsize=10.5, fontweight="bold")
  axes[0].legend(fontsize=8.3, loc="upper center")
  axes[0].grid(True, linestyle="--", alpha=0.3)

  # Panel 2: Decaimiento de Autocorrelación (ACF)
  lags = np.arange(41)
  acf_hmc = compute_autocorr(hmc_runs[0]["samples"][:, 0], max_lag=40)
  acf_rw = compute_autocorr(rwmh_runs[0]["samples"][:, 0], max_lag=40)
  axes[1].plot(lags, acf_rw, marker="s", markersize=3.5, linewidth=2.0, color="#dc2626", label="RWMH Autocorrelation")
  axes[1].plot(lags, acf_hmc, marker="o", markersize=3.5, linewidth=2.2, color="#2563eb", label="HMC Autocorrelation")
  axes[1].axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)
  axes[1].set_xlabel("Lag k")
  axes[1].set_ylabel("Autocorrelation ACF(k) on θ₁")
  axes[1].set_title("2. Chain Autocorrelation Decay", fontsize=10.5, fontweight="bold")
  axes[1].legend(fontsize=8.3, loc="upper right")
  axes[1].grid(True, linestyle="--", alpha=0.35)

  # Panel 3: Effective Sample Size (ESS) promedio por cadena
  bars = axes[2].bar(
      ["HMC\n(Leapfrog)", "RWMH\n(Gaussian)"],
      summary_df["ess_x"],
      color=["#2563eb", "#dc2626"],
      width=0.48,
      edgecolor="#111827",
      linewidth=0.9,
  )
  axes[2].set_ylabel(f"Mean ESS out of {n_samples} Draws")
  axes[2].set_title("3. Effective Sample Size (ESS) Gain", fontsize=10.5, fontweight="bold")
  axes[2].grid(axis="y", linestyle="--", alpha=0.35)
  for bar, val in zip(bars, summary_df["ess_x"]):
    axes[2].text(
        bar.get_x() + bar.get_width() / 2.0,
        val + max(summary_df["ess_x"]) * 0.03,
        f"{val:.0f}",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
    )

  plt.tight_layout()
  plt.savefig("hmc_vs_rwmh_report.png")
  print("\nReport saved as: hmc_vs_rwmh_report.png")


if __name__ == "__main__":
  main()
