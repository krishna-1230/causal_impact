"""
Streamlit app: upload a daily series, pick the campaign start, get an answer.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from causal_impact_engine.data.data_generator import DataGenerator
from causal_impact_engine.data.data_loader import DataError, load_csv, prepare_series
from causal_impact_engine.data.sample_data import SampleData
from causal_impact_engine.models.base_model import ASSUMPTIONS, placebo_test
from causal_impact_engine.models.model_factory import ModelFactory
from causal_impact_engine.utils.reporting import CausalImpactReporter
from causal_impact_engine.utils.visualization import plot_impact, plot_series

st.set_page_config(page_title="Causal Impact Engine", layout="wide")

LABELS = {"structural": "statsmodels (maximum likelihood)", "pymc": "PyMC (Bayesian)"}
SAMPLES = {
    "Marketing campaign (synthetic, true lift about 13%)": (
        SampleData.get_marketing_campaign_data, "sales",
        ["search_interest", "control_region_sales"], "2022-04-01",
    ),
    "Website redesign (synthetic, true effect zero)": (
        SampleData.get_ecommerce_data, "revenue", ["market_index", "competitor_price"], "2022-04-01",
    ),
}


def choose_data():
    """Return (data, date column, target, default covariates, default start) or None."""
    source = st.sidebar.radio("Data", ["Sample data", "Upload CSV", "Generate synthetic data"])

    if source == "Sample data":
        loader, target, covariates, start = SAMPLES[st.sidebar.selectbox("Sample dataset", list(SAMPLES))]
        return loader(), "date", target, covariates, pd.Timestamp(start)

    if source == "Generate synthetic data":
        pre = st.sidebar.slider("Days before the campaign", 30, 365, 90)
        post = st.sidebar.slider("Days of campaign", 7, 90, 30)
        effect = st.sidebar.slider("True effect (share of the average level)", -0.5, 0.5, 0.1, 0.01)
        noise = st.sidebar.slider("Noise level", 0.01, 0.5, 0.05, 0.01)
        data = DataGenerator.generate_synthetic_data(
            pre_period_days=pre, post_period_days=post, effect_size=effect,
            noise_level=noise, random_seed=42,
        )
        return data, "date", "y", ["x1", "x2"], pd.Timestamp("2023-01-01")

    uploaded = st.sidebar.file_uploader("CSV with one row per date", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV with a date column, the number you care about, and optional control columns.")
        return None
    data = load_csv(uploaded)
    columns = list(data.columns)
    if len(columns) < 2:
        raise DataError("The file needs at least a date column and a value column.")

    def guess(names, fallback):
        return next((i for i, c in enumerate(columns) if str(c).lower() in names), fallback)

    date_col = st.sidebar.selectbox("Date column", columns, index=guess({"date", "day", "week"}, 0))
    target = st.sidebar.selectbox("Target column", columns, index=guess({"sales", "revenue", "y"}, 1))
    dates = prepare_series(data, date_col, target).index
    start = dates[int(len(dates) * 0.7)]
    for column in columns:
        if str(column).lower() in {"campaign", "intervention"} and (data[column] == 1).any():
            start = pd.to_datetime(data.loc[data[column] == 1, date_col]).min()
    return data, date_col, target, [], start


def run(model_names, settings):
    models = {}
    for name in model_names:
        with st.spinner(f"Fitting {LABELS[name]}. The first PyMC fit also compiles the model."):
            models[name] = ModelFactory.create_model(name, **settings).run_inference()
    return models


def show_answer(name, model, target):
    summary = model.get_summary()
    st.markdown(f"#### {LABELS[name]}")
    box = {"worked": st.success, "hurt": st.error, "did_not_work": st.warning}.get(summary["verdict"], st.info)
    box(summary["headline"])
    left, middle, right = st.columns(3)
    left.metric("Total effect", f"{summary['cumulative_effect']:+,.0f}")
    middle.metric("Relative effect", f"{summary['relative_effect']:+.1%}")
    right.metric("P(effect > 0)", f"{summary['prob_positive']:.1%}")
    st.caption(
        f"95% interval: {summary['cumulative_effect_lower']:+,.0f} to "
        f"{summary['cumulative_effect_upper']:+,.0f} "
        f"({summary['relative_effect_lower']:+.1%} to {summary['relative_effect_upper']:+.1%})"
    )
    for warning in summary["diagnostics"]["warnings"]:
        st.warning(warning)


def analyse(data, date_col, target, default_covariates, default_start):
    st.sidebar.subheader("Analysis")
    options = [c for c in data.columns if c not in (date_col, target)]
    covariates = st.sidebar.multiselect(
        "Covariates the campaign cannot affect", options,
        default=[c for c in default_covariates if c in options],
    )
    dates = prepare_series(data, date_col, target).index
    first, last = dates[0].date(), dates[-1].date()
    default_start = min(max(default_start.date(), first), last)
    start = st.sidebar.date_input("Campaign start", default_start, min_value=first, max_value=last)
    end = st.sidebar.date_input("Campaign end", last, min_value=first, max_value=last)
    choice = st.sidebar.selectbox("Method", ["Both", LABELS["structural"], LABELS["pymc"]])
    min_lift = st.sidebar.slider("Smallest lift worth having", 0.01, 0.30, 0.05, 0.01, format="%.2f")

    st.plotly_chart(plot_series(data, date_col, target, start), width="stretch")
    st.caption("First rows of the data")
    st.dataframe(data.head(), width="stretch")

    names = list(LABELS) if choice == "Both" else [n for n, label in LABELS.items() if label == choice]
    settings = dict(
        data=data, date_col=date_col, target_col=target, covariates=covariates,
        pre_period=[first, pd.Timestamp(start) - pd.Timedelta(days=1)],
        post_period=[start, end], model_args={"min_lift": min_lift},
    )
    # Results are kept per input, so downloads and tabs do not refit and a
    # changed setting never shows a stale answer.
    key = hashlib.sha256(
        pd.util.hash_pandas_object(data).values.tobytes()
        + repr((date_col, target, covariates, start, end, names, min_lift)).encode()
    ).hexdigest()

    if st.sidebar.button("Run analysis", type="primary"):
        st.session_state.pop("placebo", None)
        st.session_state["fit"] = (key, run(names, settings))
    if st.session_state.get("fit", (None,))[0] != key:
        st.info("Set the options in the sidebar, then press Run analysis.")
        return
    models = st.session_state["fit"][1]

    answer, chart, placebo, checks, report = st.tabs(["Answer", "Charts", "Placebo test", "Checks", "Report"])
    with answer:
        for name, model in models.items():
            show_answer(name, model, target)
        st.markdown("**The answer only holds if:**\n" + "\n".join(f"- {a}" for a in ASSUMPTIONS))

    with chart:
        for name, model in models.items():
            st.markdown(f"#### {LABELS[name]}")
            st.plotly_chart(plot_impact(model.predictions, start, target), width="stretch", key=f"impact_{name}")
            st.download_button(
                "Download daily results (CSV)", model.predictions.to_csv(), f"{name}_results.csv",
                "text/csv", key=f"csv_{name}",
            )

    with placebo:
        st.write(
            "Pretend the campaign started earlier and analyse only the days before the real start. "
            "Nothing happened then, so a trustworthy method should not find an effect."
        )
        history = next(iter(models.values())).n_pre
        days = st.number_input(
            "Observations earlier than the real start", 2, max(history, 2),
            min(max(history // 4, 2), 30),
        )
        if st.button("Run placebo test"):
            try:
                st.session_state["placebo"] = (key, days, {
                    name: placebo_test(type(model), model, data, date_col, int(days))
                    for name, model in models.items()
                })
            except DataError as error:
                st.session_state.pop("placebo", None)
                st.error(str(error))
        stored = st.session_state.get("placebo")
        if stored and stored[0] == key:
            for name, fake in stored[2].items():
                summary = fake.get_summary()
                found = summary["cumulative_effect_lower"] > 0 or summary["cumulative_effect_upper"] < 0
                text = (
                    f"{LABELS[name]}, start moved {stored[1]} observations earlier: "
                    f"{summary['relative_effect']:+.1%} (95% interval {summary['relative_effect_lower']:+.1%} "
                    f"to {summary['relative_effect_upper']:+.1%})."
                )
                if not summary["diagnostics"]["converged"]:
                    st.warning(text + " The fit failed its checks, so this test is inconclusive.")
                elif found:
                    st.error(text + " An effect appeared where there was none. Do not trust the real result yet.")
                else:
                    st.success(text + " No effect found, as it should be. One pass is not proof.")

    with checks:
        for name, model in models.items():
            diagnostics = model.get_summary()["diagnostics"]
            st.markdown(f"#### {LABELS[name]}")
            st.write("Convergence checks passed." if diagnostics["converged"] else "Convergence checks FAILED.")
            st.table(pd.DataFrame(
                [(k, str(v)) for k, v in diagnostics["values"].items()], columns=["check", "value"]
            ))
            for warning in diagnostics["warnings"]:
                st.warning(warning)

    with report:
        for name, model in models.items():
            text = CausalImpactReporter.generate_report(model.get_summary(), "campaign", str(target))
            st.markdown(f"#### {LABELS[name]}")
            st.text(text)
            left, right = st.columns(2)
            left.download_button("Download text", text, f"{name}_report.txt", key=f"txt_{name}")
            right.download_button(
                "Download HTML",
                CausalImpactReporter.generate_html_report(model.get_summary(), "campaign", str(target)),
                f"{name}_report.html", "text/html", key=f"html_{name}",
            )


def main():
    st.title("Causal Impact Engine")
    st.write(
        "Did the campaign actually work? The models learn how the series behaved before it, "
        "forecast what would have happened without it, and compare that with what did happen."
    )
    try:
        chosen = choose_data()
        if chosen is not None:
            analyse(*chosen)
    except DataError as error:
        st.error(str(error))
    except Exception as error:  # last line of defence: a message, not a traceback
        st.error(f"The analysis failed ({type(error).__name__}): {error}")


if __name__ == "__main__":
    main()
