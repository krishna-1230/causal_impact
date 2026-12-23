"""
Bayesian structural time-series model sampled with PyMC.

    y_t = trend_t + weekly_t + beta * x_t + level_t + noise_t
    level_t = level_{t-1} + Normal(0, tau)
    noise_t = phi * noise_{t-1} + innovation,  stationary sd sigma

Every Gaussian quantity (trend, weekly pattern, coefficients, level walk) is
integrated out analytically:

    y ~ Normal(0, F V F' + tau^2 W + sigma^2 R(phi)),  W[i, j] = min(i, j),
    R[i, j] = phi^|i - j|

phi is summed out over a grid, so NUTS only explores the two scales: quick, and
no funnel to get stuck in. The forecast conditions the same Gaussian on the
pre-period, once per posterior draw.
"""
import warnings
from functools import lru_cache
from typing import Dict

import arviz as az
import numpy as np
import nutpie
import pymc as pm
import pytensor.tensor as pt
from pytensor.gradient import grad_undefined
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from scipy import linalg, stats
from scipy.special import logsumexp

from causal_impact_engine.models.base_model import BaseCausalModel

RHAT_LIMIT = 1.01
ESS_MINIMUM = 400
JITTER = 1e-8
# Prior scale of the daily level innovation, in pre-period standard deviations.
TAU_PRIOR = 0.1
# Noise autocorrelation values summed over, with equal prior weight.
PHI_GRID = np.array([0.0, 0.2, 0.4, 0.55, 0.68, 0.78, 0.86, 0.92, 0.97])


def _ar_correlation(positions_a, positions_b, phi: float) -> np.ndarray:
    return phi ** np.abs(np.subtract.outer(positions_a, positions_b))


def _decompose(walk: np.ndarray, features: np.ndarray, y: np.ndarray) -> Dict:
    """
    For each phi find V with V' R V = I and V' W V = diag(d). Then
    (tau^2 W + sigma^2 R)^-1 = V diag(1 / (tau^2 d + sigma^2)) V'.
    """
    positions = np.arange(len(y))
    d, g, z, log_det_r = [], [], [], []
    for phi in PHI_GRID:
        correlation = _ar_correlation(positions, positions, phi)
        eigenvalues, vectors = linalg.eigh(walk, correlation)
        d.append(np.clip(eigenvalues, 0, None))
        g.append(vectors.T @ features)
        z.append(vectors.T @ y)
        log_det_r.append((len(y) - 1) * np.log1p(-(phi**2)))
    return {
        "walk_eigenvalues": np.array(d),
        "rotated_features": np.array(g),
        "rotated_y": np.array(z),
        "log_det_correlation": np.array(log_det_r),
    }


def _log_likelihood(sigma, tau, d, g, z, log_det_r):
    """
    Log likelihood summed over the phi grid, its gradient and the phi weights.

    The rotation from _decompose and the Woodbury identity leave one solve of
    the size of the fixed effects per phi, instead of an n x n factorisation.
    """
    noise = tau**2 * d + sigma**2 + JITTER                      # (phi, n)
    weighted = g / noise[..., None]                             # (phi, n, k)
    small = np.eye(g.shape[2]) + g.transpose(0, 2, 1) @ weighted
    chol = np.linalg.cholesky(small)
    half = np.linalg.inv(chol) @ weighted.transpose(0, 2, 1)    # (phi, k, n)
    projected = (half @ z[..., None])[..., 0]
    log_det = log_det_r + np.log(noise).sum(1) + 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
    quadratic = (z**2 / noise).sum(1) - (projected**2).sum(1)
    each = -0.5 * (log_det + quadratic)

    total = logsumexp(each)
    weights = np.exp(each - total)
    alpha = z / noise - (projected[:, None, :] @ half)[:, 0, :]   # K^-1 y
    d_noise = -0.5 * (1 / noise - (half**2).sum(1) - alpha**2)
    d_sigma = weights @ (d_noise.sum(1) * 2 * sigma)
    d_tau = weights @ ((d_noise * d).sum(1) * 2 * tau)
    return total, d_sigma, d_tau, weights


class _MarginalLikelihood(Op):
    """PyTensor wrapper so PyMC can use the likelihood and gradient above."""

    def make_node(self, *inputs):
        inputs = [pt.as_tensor_variable(value) for value in inputs]
        outputs = [pt.dscalar(), pt.dscalar(), pt.dscalar(), pt.dvector()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, output_storage):
        for slot, value in zip(output_storage, _log_likelihood(*inputs)):
            slot[0] = np.asarray(value, dtype=np.float64)

    def grad(self, inputs, output_grads):
        _, d_sigma, d_tau, _ = self(*inputs)
        outer = output_grads[0]
        data_grads = [grad_undefined(self, i, inputs[i]) for i in range(2, len(inputs))]
        return [outer * d_sigma, outer * d_tau] + data_grads


@lru_cache(maxsize=1)
def _compiled_model():
    """Compile once per process; the data is swapped in for each fit."""
    with pm.Model() as model:
        d = pm.Data("walk_eigenvalues", np.ones((len(PHI_GRID), 3)))
        g = pm.Data("rotated_features", np.ones((len(PHI_GRID), 3, 2)))
        z = pm.Data("rotated_y", np.zeros((len(PHI_GRID), 3)))
        log_det_r = pm.Data("log_det_correlation", np.zeros(len(PHI_GRID)))
        sigma = pm.HalfNormal("sigma", 1.0)
        tau = pm.HalfNormal("tau", TAU_PRIOR)
        total, _, _, weights = _MarginalLikelihood()(sigma, tau, d, g, z, log_det_r)
        pm.Potential("likelihood", total)
        # Posterior weight of each phi given this draw of the scales.
        pm.Deterministic("phi_probability", weights)
    with warnings.catch_warnings():
        # Expected: the likelihood above runs as NumPy inside the compiled sampler.
        warnings.filterwarnings("ignore", message="Numba will use object mode")
        # numba backend: no C compiler needed on Windows or Linux.
        return nutpie.compile_pymc_model(model, backend="numba")


class PyMCCausalModel(BaseCausalModel):
    """
    model_args: num_samples (draws per chain, 750), tune (500), chains (4),
    cores (chains run at once, 1). A fit that fails its checks is re-sampled
    once with four times the draws.
    """

    name = "pymc"

    def _design(self, x: np.ndarray):
        """Fixed-effect columns and their prior standard deviations."""
        length = len(self.series)
        t = (np.arange(length) - self.n_pre / 2) / self.n_pre
        columns, scales = [np.ones(length), t], [1.0, 1.0]
        period = self.model_args["seasonal_period"]
        if period:
            day = np.arange(length) % period
            for k in range(period):
                columns.append((day == k) - 1.0 / period)
                scales.append(0.5)
        for j in range(len(self.covariates)):
            columns.append(x[:, j])
            scales.append(1.0)
        return np.column_stack(columns), np.array(scales)

    def _fit_forecast(self) -> Dict:
        y_pre, x = self._standardised()
        n, rows = self.n_pre, self.post_positions
        features, scales = self._design(x)
        scaled = features * scales
        linear = scaled @ scaled.T
        position = np.arange(len(self.series), dtype=float)
        walk = np.minimum.outer(position, position)

        settings = {"num_samples": 750, "tune": 500, "chains": 4, "cores": 1}
        settings.update(self.model_args)
        compiled = _compiled_model().with_data(**_decompose(walk[:n, :n], scaled[:n], y_pre))

        def sample(draws, tune):
            trace = nutpie.sample(
                compiled,
                draws=draws,
                tune=tune,
                chains=settings["chains"],
                cores=settings["cores"],
                seed=settings["seed"],
                target_accept=0.95,
                progress_bar=False,
            )
            return trace, self._diagnose(trace)

        trace, diagnostics = sample(settings["num_samples"], settings["tune"])
        if not diagnostics["converged"]:
            # Most failures are a little short of effective samples, so one
            # longer run is tried before giving up. It is checked the same way.
            trace, diagnostics = sample(4 * settings["num_samples"], 2 * settings["tune"])
            diagnostics["values"]["resampled"] = True
        self.trace = trace

        sigma_draws = trace.posterior["sigma"].values.ravel()
        tau_draws = trace.posterior["tau"].values.ravel()
        weights = trace.posterior["phi_probability"].values.reshape(len(sigma_draws), -1)
        keep = np.linspace(0, len(sigma_draws) - 1, min(1000, len(sigma_draws))).astype(int)
        sigma_draws, tau_draws, weights = sigma_draws[keep], tau_draws[keep], weights[keep]

        rng = np.random.default_rng(settings["seed"])
        phi_draws = np.array([rng.choice(PHI_GRID, p=w / w.sum()) for w in weights])
        positions = np.arange(len(self.series))
        h = len(rows)
        means = np.empty((len(keep), h))
        paths = np.empty((len(keep), h))
        total_mean, total_sd = np.empty(len(keep)), np.empty(len(keep))
        blocks = np.ix_(rows, range(n)), np.ix_(rows, rows)
        for i, (sigma, tau, phi) in enumerate(zip(sigma_draws, tau_draws, phi_draws)):
            cov = linear + tau**2 * walk + sigma**2 * _ar_correlation(positions, positions, phi)
            cov_oo = cov[:n, :n] + JITTER * np.eye(n)
            cov_po = cov[blocks[0]]
            cov_pp = cov[blocks[1]] + JITTER * np.eye(h)
            chol = linalg.cholesky(cov_oo, lower=True)
            a = linalg.solve_triangular(chol, cov_po.T, lower=True)
            b = linalg.solve_triangular(chol, y_pre, lower=True)
            means[i] = a.T @ b
            post_cov = cov_pp - a.T @ a
            post_chol = linalg.cholesky(post_cov, lower=True)
            paths[i] = means[i] + post_chol @ rng.standard_normal(h)
            total_mean[i] = means[i].sum()
            total_sd[i] = np.sqrt(post_cov.sum())

        running = np.cumsum(paths, axis=1)
        mean = means.mean(axis=0)

        # One-step predictions at the typical parameter values, for the
        # pre-period fit line and the residual check.
        sigma_mid, tau_mid, phi_mid = (np.median(v) for v in (sigma_draws, tau_draws, phi_draws))
        cov_mid = (
            linear[:n, :n] + tau_mid**2 * walk[:n, :n]
            + sigma_mid**2 * _ar_correlation(positions[:n], positions[:n], phi_mid) + JITTER * np.eye(n)
        )
        chol_mid = linalg.cholesky(cov_mid, lower=True)
        innovations = linalg.solve_triangular(chol_mid, y_pre, lower=True)
        fitted = y_pre - innovations * np.diag(chol_mid)
        burn = features.shape[1]
        fitted[:burn] = np.nan

        return {
            "fitted": fitted,
            "mean": mean,
            "lower": np.quantile(paths, 0.025, axis=0),
            "upper": np.quantile(paths, 0.975, axis=0),
            "cum_mean": np.cumsum(mean),
            "cum_lower": np.quantile(running, 0.025, axis=0),
            "cum_upper": np.quantile(running, 0.975, axis=0),
            # Averaging the exact normal CDF over draws is less noisy than counting samples.
            "prob_below": lambda total: float(np.mean(stats.norm.cdf(total, total_mean, total_sd))),
            "innovations": innovations[burn:],
            "diagnostics": diagnostics,
        }

    @staticmethod
    def _diagnose(trace) -> Dict:
        names = ["sigma", "tau"]
        rhat = az.rhat(trace, var_names=names)
        bulk = az.ess(trace, var_names=names, method="bulk")
        tail = az.ess(trace, var_names=names, method="tail")
        values = {
            "max_rhat": float(max(rhat[v] for v in names)),
            "min_ess_bulk": float(min(bulk[v] for v in names)),
            "min_ess_tail": float(min(tail[v] for v in names)),
            "divergences": int(trace.sample_stats["diverging"].sum()),
        }
        problems = []
        if not values["max_rhat"] <= RHAT_LIMIT:
            problems.append(f"r-hat is {values['max_rhat']:.3f} (limit {RHAT_LIMIT}): the chains disagree.")
        if min(values["min_ess_bulk"], values["min_ess_tail"]) < ESS_MINIMUM:
            problems.append(
                f"Effective sample size is {min(values['min_ess_bulk'], values['min_ess_tail']):.0f} "
                f"(minimum {ESS_MINIMUM}): draw more samples."
            )
        if values["divergences"]:
            problems.append(f"The sampler had {values['divergences']} divergent transitions.")
        return {"converged": not problems, "warnings": problems, "values": values}
