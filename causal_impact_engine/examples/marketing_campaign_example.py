"""
Analyse the synthetic marketing campaign with both models.

    python causal_impact_engine/examples/marketing_campaign_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from causal_impact_engine.data.sample_data import SampleData
from causal_impact_engine.models.base_model import placebo_test
from causal_impact_engine.models.model_factory import MODELS, ModelFactory
from causal_impact_engine.utils.reporting import CausalImpactReporter
from causal_impact_engine.utils.visualization import plot_impact


def main():
    data = SampleData.get_marketing_campaign_data()
    output = Path(__file__).parent / "outputs"
    output.mkdir(exist_ok=True)

    for name, model_class in MODELS.items():
        model = ModelFactory.create_model(
            name,
            data=data,
            date_col="date",
            target_col="sales",
            # Neither is moved by the campaign, unlike web_traffic and ad_spend.
            covariates=["search_interest", "control_region_sales"],
            pre_period=["2022-01-01", "2022-03-31"],
            post_period=["2022-04-01", "2022-05-15"],
        ).run_inference()
        summary = model.get_summary()
        print(CausalImpactReporter.generate_report(summary, "campaign", "sales"))

        fake = placebo_test(model_class, model, data, "date", days_earlier=30).get_summary()
        print(
            f"Placebo (start 30 days early): {fake['relative_effect']:+.1%}, 95% interval "
            f"{fake['relative_effect_lower']:+.1%} to {fake['relative_effect_upper']:+.1%}\n"
        )
        plot_impact(model.predictions, "2022-04-01", "sales").write_html(output / f"{name}.html")

    print(f"Charts written to {output}")


if __name__ == "__main__":
    main()
