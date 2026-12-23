"""
How often are the two models right? Simulated (synthetic) campaigns with a known effect.

    python -m causal_impact_engine.validation --sims 500 --workers 3

Each model is fitted once per simulated series with no campaign effect. Because
the counterfactual is built from pre-period data only, adding a lift to the
post-period moves the estimate by exactly that lift, so detection rates for any
effect size follow from the same fits.

With a true effect of zero, the false positive rate is the share of 95%
intervals that exclude zero, which is 1 - coverage.
"""
import os

# One thread per worker process; set before numpy loads.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from causal_impact_engine.models.model_factory import MODELS, ModelFactory

PRE, POST = 90, 30
SCENARIOS = {
    "random_walk": "trend, slow random walk, weekly pattern, one covariate, independent noise",
    "autocorrelated": "same, but AR(1) noise with coefficient 0.6 and no random walk",
    "misspecified": "trend slope changes before the campaign, heavy-tailed AR(2) noise (not the fitted model)",
    "contaminated": "random_walk, but the campaign also raises the covariate (assumption broken)",
}


def simulate(scenario: str, seed: int) -> pd.DataFrame:
    """One synthetic daily series with no effect of the campaign on the target."""
    rng = np.random.default_rng(seed)
    n = PRE + POST
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.normal(0, 0.6)
    weekly = np.array([-4, -2, 0, 1, 3, 6, -4])[np.arange(n) % 7]
    trend = 0.05 * np.arange(n)
    level = 0.0
    noise = rng.normal(0, 4, n)
    if scenario == "autocorrelated":
        for t in range(1, n):
            noise[t] = 0.6 * noise[t - 1] + 0.8 * noise[t]
    elif scenario == "misspecified":
        noise = rng.standard_t(3, n) * 2.3
        for t in range(2, n):
            noise[t] += 0.4 * noise[t - 1] + 0.25 * noise[t - 2]
        trend = trend + 0.1 * np.maximum(np.arange(n) - PRE // 2, 0)
    else:
        level = np.cumsum(rng.normal(0, 0.4, n))
    y = 100 + trend + level + weekly + 3 * x + noise
    if scenario == "contaminated":
        x = x.copy()
        x[PRE:] += 1.0
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n), "y": y, "x": x})


def fit_one(job):
    scenario, seed, method = job
    data = simulate(scenario, seed)
    dates = data["date"]
    model = ModelFactory.create_model(
        method, data=data, date_col="date", target_col="y", covariates=["x"],
        pre_period=[dates.iloc[0], dates.iloc[PRE - 1]], post_period=[dates.iloc[PRE], dates.iloc[-1]],
        model_args={"seed": seed + 1},
    ).run_inference()
    s = model.get_summary()
    counterfactual = data["y"].iloc[PRE:].sum() - s["cumulative_effect"]
    return {
        "scenario": scenario,
        "method": method,
        "estimate": s["cumulative_effect"],
        "lower": s["cumulative_effect_lower"],
        "upper": s["cumulative_effect_upper"],
        # With no campaign effect, the observed total is the true counterfactual.
        "total": data["y"].iloc[PRE:].sum(),
        "predicted": counterfactual,
        "converged": s["diagnostics"]["converged"],
    }


def summarise(rows) -> dict:
    frame = pd.DataFrame(rows)
    n = len(frame)

    def rate(flags):
        p = float(np.mean(flags))
        return {"rate": p, "se": float(np.sqrt(p * (1 - p) / n))}

    error = frame["estimate"] / frame["total"]
    out = {
        "sims": n,
        "failed_checks": int((~frame["converged"]).sum()),
        "bias": float(error.mean()),
        "bias_se": float(error.std(ddof=1) / np.sqrt(n)),
        "rmse": float(np.sqrt((error**2).mean())),
        "coverage": rate((frame["lower"] <= 0) & (frame["upper"] >= 0)),
        "false_positive": rate((frame["lower"] > 0) | (frame["upper"] < 0)),
        "mean_half_width": float(((frame["upper"] - frame["lower"]) / 2 / frame["total"]).mean()),
        "ruled_out_5pct_at_zero": rate(
            (frame["lower"] <= 0) & (frame["upper"] >= 0) & (frame["upper"] / frame["predicted"].abs() < 0.05)
        ),
    }
    for lift in (0.05, 0.10):
        out[f"detected_at_{int(lift * 100)}pct"] = rate(frame["lower"] + lift * frame["total"] > 0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sims", type=int, default=500, help="simulations per scenario")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--methods", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    args = parser.parse_args()

    results = {}
    print(f"SYNTHETIC data, {PRE} days before and {POST} days of campaign, {args.sims} simulations per row")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for scenario in args.scenarios:
            print(f"\n{scenario}: {SCENARIOS[scenario]}", flush=True)
            for method in args.methods:
                jobs = [(scenario, seed, method) for seed in range(args.sims)]
                r = summarise(list(pool.map(fit_one, jobs, chunksize=4)))
                results[f"{scenario}/{method}"] = r
                pct = lambda k: f"{r[k]['rate']:.1%} +/- {r[k]['se']:.1%}"
                print(
                    f"  {method:10s} bias {r['bias']:+.2%} +/- {r['bias_se']:.2%} | rmse {r['rmse']:.2%} | "
                    f"coverage {pct('coverage')} | false positive {pct('false_positive')} | "
                    f"half-width {r['mean_half_width']:.2%} | detected 5% lift {pct('detected_at_5pct')} | "
                    f"detected 10% lift {pct('detected_at_10pct')} | ruled out 5% at zero "
                    f"{pct('ruled_out_5pct_at_zero')} | failed fit checks {r['failed_checks']}",
                    flush=True,
                )
    print("\nJSON " + json.dumps(results))


if __name__ == "__main__":
    main()
