"""
Everything the two models share.

A model only ever learns from the pre-period. It returns the joint predictive
distribution of the post-period under "no campaign", and the effect is what was
observed minus that. Keeping the split here means neither model can let
post-period sales leak into its counterfactual.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from causal_impact_engine.data.data_loader import (
    MIN_PRE_OBSERVATIONS,
    DataError,
    prepare_series,
    seasonal_period,
)

ASSUMPTIONS = (
    "The campaign did not change any covariate.",
    "Nothing else that affects the target changed when the campaign started.",
    "The pattern and the link to the covariates seen before the campaign would have carried on.",
)


class BaseCausalModel(ABC):
    """Base class for counterfactual forecasting models."""

    name = "base"

    def __init__(
        self,
        data: pd.DataFrame,
        pre_period: List[str],
        post_period: List[str],
        target_col: str = "y",
        date_col: str = "date",
        covariates: Optional[List[str]] = None,
        model_args: Optional[Dict] = None,
    ):
        """
        Args:
            data: one row per date
            pre_period: [first, last] date before the campaign
            post_period: [first, last] date of the campaign window
            target_col: column to measure the effect on
            date_col: column holding the dates
            covariates: control columns the campaign cannot have affected
            model_args: settings; "seed", "seasonal_period", "min_lift" (the
                smallest relative lift worth having, default 0.05)
        """
        self.target_col = target_col
        self.covariates = list(covariates or [])
        series = prepare_series(data, date_col, target_col, self.covariates)

        try:
            pre_start, pre_end = (pd.Timestamp(d) for d in pre_period)
            post_start, post_end = (pd.Timestamp(d) for d in post_period)
        except (ValueError, TypeError) as error:
            raise DataError(f"Each period must be two dates [first, last]: {error}")
        if pre_start > pre_end or post_start > post_end:
            raise DataError("A period starts after it ends.")
        if pre_end >= post_start:
            raise DataError("The pre-period must end before the campaign starts.")
        if pre_start < series.index[0] or post_end > series.index[-1]:
            raise DataError(
                f"The periods reach outside the data, which runs from "
                f"{series.index[0].date()} to {series.index[-1].date()}."
            )

        self.series = series.loc[pre_start:post_end]
        in_pre = self.series.index <= pre_end
        in_post = self.series.index >= post_start
        self.n_pre, self.n_post = int(in_pre.sum()), int(in_post.sum())
        self.pre_index = self.series.index[in_pre]
        self.post_index = self.series.index[in_post]
        # Row positions, so a gap between the periods still counts as elapsed time.
        self.post_positions = np.flatnonzero(in_post)
        self.post_start = post_start

        if self.n_pre < MIN_PRE_OBSERVATIONS:
            raise DataError(
                f"Only {self.n_pre} observations before the campaign; at least "
                f"{MIN_PRE_OBSERVATIONS} are needed to learn what normal looks like."
            )
        if self.n_post < 1:
            raise DataError("There are no observations in the campaign period.")
        if self.series[target_col][in_pre].std() == 0:
            raise DataError("The target never changes before the campaign, so there is nothing to model.")
        for column in self.covariates:
            if self.series[column][in_pre].std() == 0:
                raise DataError(
                    f"Covariate '{column}' is constant before the campaign, so its effect cannot be learned."
                )

        self.model_args = {"seed": 1, "min_lift": 0.05, "seasonal_period": seasonal_period(series.index)}
        self.model_args.update(model_args or {})
        self.results = None
        self.predictions = None

    # Standardised copies keep the optimiser and the sampler well scaled.
    def _standardised(self):
        y = self.series[self.target_col].to_numpy()
        x = self.series[self.covariates].to_numpy(dtype=float)
        self.y_mean = y[: self.n_pre].mean()
        self.y_std = y[: self.n_pre].std()
        if self.covariates:
            x = (x - x[: self.n_pre].mean(axis=0)) / x[: self.n_pre].std(axis=0)
        return (y[: self.n_pre] - self.y_mean) / self.y_std, x

    @abstractmethod
    def _fit_forecast(self) -> Dict:
        """
        Fit on the pre-period and forecast the post-period.

        Returns a dict in standardised units:
            fitted            (n_pre,) in-sample one-step expectations
            mean              (n_post,) expected counterfactual
            lower, upper      (n_post,) 95% interval for each day
            cum_mean          (n_post,) expected running total
            cum_lower, cum_upper (n_post,) 95% interval of the running total
            prob_below        probability the counterfactual total is below a given value
            innovations       (n_pre,) standardised one-step errors
            diagnostics       {"converged": bool, "warnings": [...], "values": {...}}
        """

    def run_inference(self) -> "BaseCausalModel":
        out = self._fit_forecast()
        actual = self.series[self.target_col]
        post_actual = actual.iloc[self.post_positions].to_numpy()
        scale, shift = self.y_std, self.y_mean
        steps = np.arange(1, self.n_post + 1)

        frame = pd.DataFrame({"actual": actual})
        for column in (
            "prediction", "prediction_lower", "prediction_upper",
            "effect", "effect_lower", "effect_upper",
            "cum_effect", "cum_effect_lower", "cum_effect_upper",
        ):
            frame[column] = np.nan
        frame.loc[self.pre_index, "prediction"] = out["fitted"] * scale + shift

        mean = out["mean"] * scale + shift
        low = out["lower"] * scale + shift
        high = out["upper"] * scale + shift
        post = self.post_index
        frame.loc[post, "prediction"] = mean
        frame.loc[post, "prediction_lower"] = low
        frame.loc[post, "prediction_upper"] = high
        frame.loc[post, "effect"] = post_actual - mean
        frame.loc[post, "effect_lower"] = post_actual - high
        frame.loc[post, "effect_upper"] = post_actual - low

        observed_total = np.cumsum(post_actual)
        cum_mean = out["cum_mean"] * scale + shift * steps
        cum_low = out["cum_lower"] * scale + shift * steps
        cum_high = out["cum_upper"] * scale + shift * steps
        frame.loc[post, "cum_effect"] = observed_total - cum_mean
        frame.loc[post, "cum_effect_lower"] = observed_total - cum_high
        frame.loc[post, "cum_effect_upper"] = observed_total - cum_low
        frame["intervention"] = (frame.index >= self.post_start).astype(int)
        self.predictions = frame

        total = frame.loc[post[-1]]
        counterfactual_total = abs(cum_mean[-1]) or np.nan
        prob_positive = out["prob_below"]((observed_total[-1] - shift * self.n_post) / scale)

        diagnostics = out["diagnostics"]
        diagnostics["warnings"] += self._data_warnings(out["innovations"])

        summary = {
            "model": self.name,
            "n_pre": self.n_pre,
            "n_post": self.n_post,
            "prob_positive": float(prob_positive),
            "min_lift": self.model_args["min_lift"],
            "diagnostics": diagnostics,
            "assumptions": list(ASSUMPTIONS),
        }
        for key, column in (("", "cum_effect"), ("_lower", "cum_effect_lower"), ("_upper", "cum_effect_upper")):
            value = float(total[column])
            summary["cumulative_effect" + key] = value
            summary["average_effect" + key] = value / self.n_post
            summary["relative_effect" + key] = value / counterfactual_total
        summary.update(verdict(summary))
        self.results = summary
        return self

    def _data_warnings(self, innovations: np.ndarray) -> List[str]:
        warnings = []
        lag = min(14, len(innovations) // 4)
        if acorr_ljungbox(innovations, lags=[lag])["lb_pvalue"].iloc[0] < 0.01:
            warnings.append(
                "The model's pre-period errors are still correlated over time, so it is missing "
                "some structure and the interval may be too narrow."
            )
        if self.n_post > self.n_pre / 2:
            warnings.append(
                f"The campaign window ({self.n_post}) is long compared with the history "
                f"({self.n_pre}); treat the later dates with caution."
            )
        for column in self.covariates:
            pre = self.series[column].iloc[: self.n_pre]
            recent = pre.iloc[-min(28, self.n_pre):]
            after = self.series[column].iloc[self.post_positions]
            if abs(after.mean() - recent.mean()) > 2 * pre.std():
                warnings.append(
                    f"Covariate '{column}' jumped when the campaign started. If the campaign caused "
                    "that, remove it: the estimate would be wrong."
                )
        return warnings

    def get_summary(self) -> Dict:
        if self.results is None:
            raise ValueError("Model has not been run yet. Call run_inference() first.")
        return self.results


def verdict(summary: Dict) -> Dict[str, str]:
    """Turn the interval into one of four plain answers."""
    low, high = summary["relative_effect_lower"], summary["relative_effect_upper"]
    min_lift = summary["min_lift"]
    if not summary["diagnostics"]["converged"]:
        return {
            "verdict": "unclear",
            "headline": "The data cannot tell: the model fit failed its convergence checks.",
        }
    if low > 0:
        return {"verdict": "worked", "headline": "The campaign probably worked."}
    if high < 0:
        return {
            "verdict": "hurt",
            "headline": "The campaign probably did not work: the target came in below the expected level.",
        }
    if high < min_lift:
        return {
            "verdict": "did_not_work",
            "headline": (
                f"The campaign probably did not work: a lift of {min_lift:.0%} or more is outside "
                "the 95% interval."
            ),
        }
    return {
        "verdict": "unclear",
        "headline": (
            "The data cannot tell: the interval includes both no effect and a lift of "
            f"{min_lift:.0%} or more."
        ),
    }


def placebo_test(model_class, model: BaseCausalModel, data: pd.DataFrame, date_col: str, days_earlier: int):
    """
    Re-run with a fake, earlier start date using only pre-campaign rows.

    Nothing happened on the fake date, so a method that reports an effect there
    should not be trusted for the real one.
    """
    if days_earlier < 2:
        raise DataError("Move the start date at least 2 observations earlier.")
    remaining = model.n_pre - days_earlier
    if remaining < MIN_PRE_OBSERVATIONS:
        raise DataError(
            f"Moving the start {days_earlier} observations earlier leaves {max(remaining, 0)} to learn "
            f"from; at least {MIN_PRE_OBSERVATIONS} are needed."
        )
    index = model.pre_index
    fake = model_class(
        data=data,
        pre_period=[index[0], index[remaining - 1]],
        post_period=[index[remaining], index[-1]],
        target_col=model.target_col,
        date_col=date_col,
        covariates=model.covariates,
        model_args=model.model_args,
    )
    return fake.run_inference()
