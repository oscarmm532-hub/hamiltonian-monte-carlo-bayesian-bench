import time
import numpy as np


class BananaTarget:
  """Distribución posterior 2D de alta curvatura (Rosenbrock / Banana) con gradiente analítico."""

  def __init__(self, b: float = 0.08, sigma_x: float = 3.0):
    self.b = b
    self.sigma_x = sigma_x
    self.inv_var_x = 1.0 / (sigma_x**2)

  def log_prob(self, q: np.ndarray) -> float:
    x, y = q[0], q[1]
    u = y - self.b * (x**2 - self.sigma_x**2)
    return float(-0.5 * (x**2) * self.inv_var_x - 0.5 * (u**2))

  def grad_log_prob(self, q: np.ndarray) -> np.ndarray:
    x, y = q[0], q[1]
    u = y - self.b * (x**2 - self.sigma_x**2)
    gx = -x * self.inv_var_x + 2.0 * self.b * x * u
    gy = -u
    return np.array([gx, gy], dtype=float)


def leapfrog_integrator(
    q_init: np.ndarray,
    p_init: np.ndarray,
    target: BananaTarget,
    step_size: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Integrador simpléctico Leapfrog reversible que conserva energía Hamiltoniana."""
  q = q_init.copy()
  p = p_init.copy()

  # Medio paso inicial de momento
  p = p + 0.5 * step_size * target.grad_log_prob(q)
  for step in range(n_steps):
    q = q + step_size * p
    if step != n_steps - 1:
      p = p + step_size * target.grad_log_prob(q)
  # Medio paso final de momento
  p = p + 0.5 * step_size * target.grad_log_prob(q)
  # Negar momento para reversibilidad exacta
  return q, -p


def sample_hmc(
    target: BananaTarget,
    q0: np.ndarray,
    n_samples: int = 4000,
    burn_in: int = 500,
    step_size: float = 0.14,
    n_leapfrog: int = 18,
    seed: int = 42,
) -> dict:
  """Muestreador Hamiltonian Monte Carlo (HMC) con corrección de aceptación de Metropolis."""
  rng = np.random.default_rng(seed)
  total = n_samples + burn_in
  dim = len(q0)
  chain = np.zeros((total, dim), dtype=float)
  accepted = 0
  energy_drifts = []

  q_curr = q0.astype(float).copy()
  logp_curr = target.log_prob(q_curr)

  t0 = time.perf_counter()
  for i in range(total):
    p_curr = rng.normal(0.0, 1.0, size=dim)
    h_curr = -logp_curr + 0.5 * float(np.dot(p_curr, p_curr))

    q_prop, p_prop = leapfrog_integrator(q_curr, p_curr, target, step_size, n_leapfrog)
    logp_prop = target.log_prob(q_prop)
    h_prop = -logp_prop + 0.5 * float(np.dot(p_prop, p_prop))

    delta_h = h_prop - h_curr
    if np.isfinite(delta_h) and np.log(rng.random()) < -delta_h:
      q_curr = q_prop
      logp_curr = logp_prop
      if i >= burn_in:
        accepted += 1
        energy_drifts.append(abs(delta_h))

    chain[i] = q_curr

  elapsed_sec = time.perf_counter() - t0
  return {
      "samples": chain[burn_in:],
      "accept_rate": accepted / n_samples,
      "mean_abs_energy_drift": float(np.mean(energy_drifts)) if energy_drifts else 0.0,
      "elapsed_sec": elapsed_sec,
  }


def sample_rwmh(
    target: BananaTarget,
    q0: np.ndarray,
    n_samples: int = 4000,
    burn_in: int = 500,
    proposal_std: float = 0.55,
    seed: int = 42,
) -> dict:
  """Baseline Random-Walk Metropolis-Hastings (RWMH) con propuesta Gaussiana isotrópica."""
  rng = np.random.default_rng(seed)
  total = n_samples + burn_in
  dim = len(q0)
  chain = np.zeros((total, dim), dtype=float)
  accepted = 0

  q_curr = q0.astype(float).copy()
  logp_curr = target.log_prob(q_curr)

  t0 = time.perf_counter()
  for i in range(total):
    q_prop = q_curr + rng.normal(0.0, proposal_std, size=dim)
    logp_prop = target.log_prob(q_prop)
    log_alpha = logp_prop - logp_curr
    if np.log(rng.random()) < log_alpha:
      q_curr = q_prop
      logp_curr = logp_prop
      if i >= burn_in:
        accepted += 1
    chain[i] = q_curr

  elapsed_sec = time.perf_counter() - t0
  return {
      "samples": chain[burn_in:],
      "accept_rate": accepted / n_samples,
      "elapsed_sec": elapsed_sec,
  }
