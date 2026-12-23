"""
Plain-language reports from a model summary.
"""
import html
from typing import Dict

METHOD_NAMES = {
    "structural": "statsmodels structural time series (maximum likelihood)",
    "pymc": "PyMC Bayesian structural time series",
}


class CausalImpactReporter:
    """Turn a summary into text or HTML."""

    @staticmethod
    def generate_report(summary: Dict, intervention_name: str = "campaign", target_name: str = "target") -> str:
        lines = [
            f"Impact of the {intervention_name} on {target_name}",
            "",
            summary["headline"],
            "",
            f"Estimated total effect: {summary['cumulative_effect']:+,.1f} "
            f"(95% interval {summary['cumulative_effect_lower']:+,.1f} to "
            f"{summary['cumulative_effect_upper']:+,.1f})",
            f"Relative to the expected level: {summary['relative_effect']:+.1%} "
            f"(95% interval {summary['relative_effect_lower']:+.1%} to "
            f"{summary['relative_effect_upper']:+.1%})",
            f"Probability the effect is above zero, under the model: {summary['prob_positive']:.1%}",
            "",
            f"Method: {METHOD_NAMES[summary['model']]}; {summary['n_pre']} observations before the "
            f"{intervention_name}, {summary['n_post']} during it.",
            "",
            "This answer only holds if:",
        ]
        lines += [f"- {item}" for item in summary["assumptions"]]
        warnings = summary["diagnostics"]["warnings"]
        if warnings:
            lines += ["", "Warnings:"] + [f"- {item}" for item in warnings]
        else:
            lines += ["", "Fit checks: passed."]
        return "\n".join(lines) + "\n"

    @staticmethod
    def generate_html_report(summary: Dict, intervention_name: str = "campaign", target_name: str = "target") -> str:
        # Column names come from uploaded files, so everything is escaped.
        text = CausalImpactReporter.generate_report(summary, intervention_name, target_name)
        return (
            "<!DOCTYPE html>\n<html><head><meta charset='utf-8'><title>Causal impact report</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:48rem;margin:2rem auto;padding:0 1rem}"
            "pre{white-space:pre-wrap;font:inherit;line-height:1.5}</style></head>"
            f"<body><pre>{html.escape(text)}</pre></body></html>\n"
        )
