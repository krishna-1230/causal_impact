import numpy as np
import pytest

from causal_impact_engine.data.data_loader import DataError
from causal_impact_engine.data.sample_data import SampleData
from causal_impact_engine.models.base_model import placebo_test, verdict
from causal_impact_engine.models.model_factory import ModelFactory
from causal_impact_engine.models.structural_model import StructuralModel
from causal_impact_engine.utils.reporting import CausalImpactReporter
from helpers import POST, PRE, arguments, campaign


def fit(method, data, **overrides):
    return ModelFactory.create_model(method, **arguments(data, **overrides)).run_inference()


@pytest.fixture(scope="module")
def lifted():
    return fit("structural", campaign(effect=10))


def test_recovers_a_known_effect(lifted):
    s = lifted.get_summary()
    assert s["cumulative_effect_lower"] < 10 * POST < s["cumulative_effect_upper"]
    assert s["cumulative_effect"] == pytest.approx(10 * POST, rel=0.25)
    assert s["verdict"] == "worked"


def test_does_not_invent_an_effect():
    """The main claim would be false if campaigns that did nothing were called successes."""
    verdicts = [fit("structural", campaign(seed=seed)).get_summary()["verdict"] for seed in range(20)]
    assert verdicts.count("worked") + verdicts.count("hurt") <= 3


def test_pymc_samples_and_recovers_a_known_effect():
    s = fit("pymc", campaign(effect=10)).get_summary()
    values = s["diagnostics"]["values"]
    assert s["diagnostics"]["converged"], s["diagnostics"]["warnings"]
    assert values["max_rhat"] <= 1.01 and values["divergences"] == 0 and values["min_ess_bulk"] >= 400
    assert s["cumulative_effect_lower"] < 10 * POST < s["cumulative_effect_upper"]
    assert s["verdict"] == "worked"


@pytest.mark.parametrize("method", ["structural", "pymc"])
def test_post_period_sales_cannot_influence_the_counterfactual(method):
    quiet, loud = fit(method, campaign()), fit(method, campaign(effect=50))
    for column in ("prediction", "prediction_lower", "prediction_upper"):
        np.testing.assert_allclose(quiet.predictions[column], loud.predictions[column])
    gap = loud.get_summary()["cumulative_effect"] - quiet.get_summary()["cumulative_effect"]
    assert gap == pytest.approx(50 * POST)


@pytest.mark.parametrize("method", ["structural", "pymc"])
def test_uncertainty_about_the_total_grows_with_time(method):
    post = fit(method, campaign()).predictions.dropna(subset=["cum_effect"])
    widths = (post["cum_effect_upper"] - post["cum_effect_lower"]).to_numpy()
    assert np.all(np.diff(widths) > 0)


def test_structural_daily_variance_matches_statsmodels_forecast(lifted):
    """Independent check of the hand-written forecast covariance."""
    y, x = lifted._standardised()
    model = lifted._build(y, x[:PRE])
    reference = model.fit(disp=False, maxiter=500).get_forecast(POST, exog=x[PRE:])
    ours = lifted._fit_forecast()
    np.testing.assert_allclose(ours["mean"], reference.predicted_mean, rtol=1e-6)
    half_width = (ours["upper"] - ours["lower"]) / 2
    ratio = half_width / reference.se_mean
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)


def test_warns_when_a_covariate_moves_with_the_campaign():
    data = SampleData.get_marketing_campaign_data()
    model = ModelFactory.create_model(
        "structural", data=data, date_col="date", target_col="sales", covariates=["ad_spend"],
        pre_period=["2022-01-01", "2022-03-31"], post_period=["2022-04-01", "2022-05-15"],
    ).run_inference()
    assert any("ad_spend" in w for w in model.get_summary()["diagnostics"]["warnings"])


def test_placebo_uses_only_pre_campaign_rows():
    data = campaign(effect=30)
    model = fit("structural", data)
    fake = placebo_test(StructuralModel, model, data, "date", 20)
    assert fake.predictions.index[-1] == model.pre_index[-1]
    assert fake.n_post == 20
    s = fake.get_summary()
    assert s["cumulative_effect_lower"] < 0 < s["cumulative_effect_upper"]
    with pytest.raises(DataError, match="at least 28"):
        placebo_test(StructuralModel, model, data, "date", PRE - 10)


@pytest.mark.parametrize("low, high, converged, expected", [
    (0.02, 0.10, True, "worked"),
    (-0.10, -0.01, True, "hurt"),
    (-0.02, 0.03, True, "did_not_work"),
    (-0.02, 0.20, True, "unclear"),
    (0.02, 0.10, False, "unclear"),
])
def test_verdict(low, high, converged, expected):
    summary = {
        "relative_effect_lower": low, "relative_effect_upper": high, "min_lift": 0.05,
        "diagnostics": {"converged": converged},
    }
    assert verdict(summary)["verdict"] == expected


def test_report_states_the_assumption_and_escapes_html(lifted):
    text = CausalImpactReporter.generate_report(lifted.get_summary())
    assert "did not change any covariate" in text
    page = CausalImpactReporter.generate_html_report(lifted.get_summary(), target_name="<script>")
    assert "<script>" not in page
