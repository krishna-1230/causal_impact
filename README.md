# Causal Impact Engine

Did the marketing campaign actually work? Give it a sales series and the date the campaign started. It
forecasts what sales would have been without the campaign, compares that with what happened, and answers
with one of: probably worked, probably did not, or the data cannot tell, with a 95% interval.

## How it works

1. Check the data: evenly spaced unique dates, no gaps or missing values, at least 28 observations before
   the campaign.
2. Fit on the pre-campaign period only: trend, weekly pattern, covariates you choose.
3. Forecast the campaign period (the counterfactual).
4. Subtract it from the observed values, per day and cumulatively.
5. Turn the interval into an answer. "Did not work" means a lift as large as the one you care about
   (default 5%) is outside the interval.

Both models use the same structure:

```
y_t = drift + weekly pattern + beta * covariates_t + level_t + noise_t
level_t = level_{t-1} + random step          noise_t = phi * noise_{t-1} + innovation
```

- **PyMC** (PyMC 5): Bayesian. The trend, weekly pattern, coefficients and level walk are integrated out
  analytically, `phi` is summed over a grid, and NUTS samples the two noise scales. Parameter uncertainty
  is in the interval. It is sampled with `nutpie` on `numba`, so no C compiler is needed.
- **statsmodels** (`UnobservedComponents`): the same structure fitted by maximum likelihood with a Kalman
  filter. The variances are plugged in as if known, so its interval can be too narrow.

The campaign period's sales are never used to fit either model, so they cannot bend the counterfactual.
The forecast interval for the running total widens with time and accounts for correlation between days.
The two methods share their assumptions: when they agree, that does not test the assumptions.

## The assumptions

The answer is only causal if:

- the campaign did not change any covariate (ad spend and web traffic usually fail this);
- nothing else that affects sales changed when the campaign started;
- the pre-campaign pattern would have carried on.

No check can prove these. The app warns when a covariate jumps at the start date, and offers a **placebo
test**: move the start date earlier, using only pre-campaign data, and confirm no effect appears.

## Run it

Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run causal_impact_engine/frontend/app.py
```

The first PyMC fit compiles the model and takes longer; fits take seconds after that. The app includes two
synthetic sample datasets (one campaign with a real effect, one redesign with none). Your CSV needs a date
column, a target column and, optionally, covariates that also cover the campaign period.

From Python:

```python
from causal_impact_engine.data.sample_data import SampleData
from causal_impact_engine.models.model_factory import ModelFactory

model = ModelFactory.create_model(
    "pymc",  # or "structural"
    data=SampleData.get_marketing_campaign_data(),
    date_col="date",
    target_col="sales",
    covariates=["search_interest", "control_region_sales"],
    pre_period=["2022-01-01", "2022-03-31"],
    post_period=["2022-04-01", "2022-05-15"],
).run_inference()
print(model.get_summary()["headline"])
```

See also `causal_impact_engine/examples/marketing_campaign_example.py` and
`causal_impact_engine/notebooks/causal_impact_tutorial.ipynb`.

Every fit is checked. PyMC: r-hat at most 1.01, effective sample size at least 400, no divergences.
A PyMC fit that fails is re-sampled once with four times the draws. statsmodels: the optimiser converged. A
check that still fails is shown and the answer becomes "cannot tell". Both
also warn if pre-campaign errors are still autocorrelated.

## Test it

```bash
pip install -r requirements-dev.txt
pytest causal_impact_engine/tests
```

No network or credentials needed. Includes real PyMC sampling.

## How often is it right?

Measured on **synthetic** campaigns only: 90 days before, 30 days of campaign, one covariate, a known
effect. No real campaign data was used.

```bash
python -m causal_impact_engine.validation --sims 400 --workers 3 --methods pymc
python -m causal_impact_engine.validation --sims 1000 --workers 1 --methods structural
```

| Scenario | Model | Sims | Bias | 95% coverage | False positives | Detected, 5% lift | Detected, 10% lift | Failed checks |
|---|---|---|---|---|---|---|---|---|
| Random walk level, independent noise | PyMC | 400 | +0.3 ± 0.1% | 97.5 ± 0.8% | 2.5% | 66% | 99% | 0 |
| | statsmodels | 1000 | +0.1 ± 0.1% | **88.6 ± 1.0%** | **11.4%** | 67% | 98% | 1 |
| Autocorrelated noise, AR(1) 0.6 | PyMC | 400 | +0.6 ± 0.1% | 99.5 ± 0.4% | 0.5% | 46% | 96% | 16 |
| | statsmodels | 1000 | +0.1 ± 0.1% | 96.4 ± 0.6% | 3.6% | 49% | 92% | 1 |
| Not the fitted model (slope change, heavy-tailed AR(2)) | PyMC | 400 | +2.1 ± 0.1% | **91.2 ± 1.4%** | **8.8%** | 56% | 93% | 19 |
| | statsmodels | 1000 | +1.0 ± 0.1% | **91.1 ± 0.9%** | **8.9%** | 45% | 78% | 1 |
| Campaign also moves the covariate | PyMC | 400 | -2.5 ± 0.1% | **85.0 ± 1.8%** | **15.0%** | 17% | 87% | 0 |
| | statsmodels | 1000 | -2.7 ± 0.1% | **69.0 ± 1.5%** | **31.0%** | 25% | 85% | 1 |

- **Bias**: mean error of the estimated total effect, as a share of the true total.
- **Coverage**: how often the 95% interval holds the truth. When the true effect is zero, the false
  positive rate is 100% minus this.
- **Detected**: how often the interval lies wholly above zero for a true lift of that size.
- `+/-` is one Monte Carlo standard error.

What this says:

- **statsmodels intervals are too narrow** when the level wanders: about one campaign in nine that did
  nothing looks like it had an effect. PyMC is the one to trust there, at the price of being conservative
  when noise is merely autocorrelated.
- **A 5% lift is often missed** with 90 days of history: detection is roughly a coin toss to two in three.
  "The data cannot tell" is a normal answer.
- **When the data does not match the model, coverage drops** to about 91% and the estimate is biased upward.
- **A covariate that the campaign moves breaks the estimate**, biasing it downward, and no setting fixes it.
- A few PyMC fits (up to 5% of a scenario) still fail a convergence check after the longer run; those are
  answered "cannot tell". The table counts their intervals as they are.

## Known limits

- One series, one campaign, additive effect. No yearly seasonality, holidays or multiplicative effects.
- Weekly seasonality is assumed for daily data and none for coarser data.
- Covariate effects are linear and constant.
- A level shift or promotion near the start date that you did not model will be credited to the campaign.
- The relative effect divides by the expected total as a fixed number, so its interval ignores that
  denominator's uncertainty.
- The `causalimpact` package is not used: version 0.2.6 fails on current pandas
  (`is_datetime_or_timedelta_dtype`). The approach follows Brodersen et al. (2015), *Inferring causal
  impact using Bayesian structural time-series models*, but is not a reimplementation of Google's package
  (no spike-and-slab covariate selection).

## Layout

```
causal_impact_engine/
  data/         loading, validation, synthetic data
  models/       shared split, verdict and placebo; the two models
  utils/        report text and Plotly charts
  frontend/     Streamlit app
  validation.py simulation study
  tests/
```

## License

MIT
