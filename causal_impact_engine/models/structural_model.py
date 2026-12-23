"""
Structural time-series model fitted by maximum likelihood with statsmodels.

    y_t = level_t + weekly_t + beta * x_t + ar_t + noise_t
    level_t = level_{t-1} + drift + level noise
    ar_t = phi * ar_{t-1} + innovation

The regression and seasonal coefficients sit in the Kalman filter's state, so
their uncertainty reaches the forecast. The variances are plugged in at their
maximum likelihood values, which makes intervals slightly narrow on short series.
"""
import warnings
from typing import Dict

import numpy as np
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.structural import UnobservedComponents

from causal_impact_engine.models.base_model import BaseCausalModel


def _maximise(model):
    """
    Fit by L-BFGS. Variances at the zero boundary can stall its line search, so
    a failed run is restarted from a derivative-free search.
    """
    with warnings.catch_warnings():
        # Failure is reported through the diagnostics instead.
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = model.fit(disp=False, maxiter=500)
        if not fit.mle_retvals.get("converged", True):
            start = model.fit(disp=False, maxiter=2000, method="powell").params
            fit = model.fit(start_params=start, disp=False, maxiter=500)
    return fit, bool(fit.mle_retvals.get("converged", True))


class StructuralModel(BaseCausalModel):
    """Local level with drift, AR(1) noise, fixed weekly pattern and regression."""

    name = "structural"

    def _build(self, endog, exog):
        return UnobservedComponents(
            endog,
            level=True,
            stochastic_level=True,
            trend=True,
            stochastic_trend=False,
            irregular=True,
            autoregressive=1,
            seasonal=self.model_args["seasonal_period"],
            stochastic_seasonal=False,
            exog=exog,
            mle_regression=False,
            use_exact_diffuse=True,
        )

    def _fit_forecast(self) -> Dict:
        y_pre, x = self._standardised()
        n, length = self.n_pre, len(self.series)
        exog = x if self.covariates else None

        pre_model = self._build(y_pre, None if exog is None else exog[:n])
        fit, converged = _maximise(pre_model)

        # Filter again over the full span with the post-period marked missing:
        # covariates are used there, sales are not.
        padded = np.full(length, np.nan)
        padded[:n] = y_pre
        full = self._build(padded, exog)
        filtered = full.filter(fit.params)

        ssm = full.ssm
        design = ssm["design"]
        transition = ssm["transition"]
        transition = transition[..., 0] if transition.ndim == 3 else transition
        obs_var = float(np.ravel(ssm["obs_cov"])[0])

        rows = self.post_positions
        h = len(rows)
        z = np.array([design[0, :, t] if design.ndim == 3 else design[0] for t in rows])
        states = filtered.predicted_state[:, rows].T
        covs = [filtered.predicted_state_cov[:, :, t] for t in rows]
        mean = np.sum(z * states, axis=1)

        # Forecast errors are correlated over time (they share the same future
        # level), so the variance of a total needs the off-diagonal terms.
        sigma = np.zeros((h, h))
        for i in range(h):
            carried, position = covs[i] @ z[i], rows[i]
            for j in range(i, h):
                while position < rows[j]:
                    carried, position = transition @ carried, position + 1
                sigma[i, j] = sigma[j, i] = z[j] @ carried + (obs_var if i == j else 0.0)

        lower_triangle = np.tril(np.ones((h, h)))
        cum_mean = lower_triangle @ mean
        cum_sd = np.sqrt(np.einsum("ij,jk,ik->i", lower_triangle, sigma, lower_triangle))
        sd = np.sqrt(np.diag(sigma))

        n_estimated = pre_model.k_states + pre_model.k_params
        dof = max(n - n_estimated, 3)
        q = stats.t.ppf(0.975, dof)

        burn = pre_model.k_states
        fitted = filtered.forecasts[0, :n].copy()
        fitted[:burn] = np.nan
        innovations = filtered.standardized_forecasts_error[0, burn:n]

        problems = []
        if not converged:
            problems.append("The maximum likelihood optimiser did not converge.")

        return {
            "fitted": fitted,
            "mean": mean,
            "lower": mean - q * sd,
            "upper": mean + q * sd,
            "cum_mean": cum_mean,
            "cum_lower": cum_mean - q * cum_sd,
            "cum_upper": cum_mean + q * cum_sd,
            "prob_below": lambda total: stats.t.cdf((total - cum_mean[-1]) / cum_sd[-1], dof),
            "innovations": innovations[np.isfinite(innovations)],
            "diagnostics": {
                "converged": converged,
                "warnings": problems,
                "values": {"optimiser_converged": converged},
            },
        }
