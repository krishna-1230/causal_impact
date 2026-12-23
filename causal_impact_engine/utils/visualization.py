"""
Plotly figures.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BAND = "rgba(31, 119, 180, 0.18)"


def _band(figure, frame: pd.DataFrame, lower: str, upper: str, row: int, showlegend: bool):
    post = frame.dropna(subset=[lower, upper])
    figure.add_trace(
        go.Scatter(x=post.index, y=post[upper], line=dict(width=0), hoverinfo="skip", showlegend=False),
        row=row, col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=post.index, y=post[lower], line=dict(width=0), fill="tonexty", fillcolor=BAND,
            name="95% interval", showlegend=showlegend,
        ),
        row=row, col=1,
    )


def plot_series(data: pd.DataFrame, date_col: str, target_col: str, start) -> go.Figure:
    """The raw target with the campaign start marked."""
    ordered = data.sort_values(date_col)
    figure = go.Figure(go.Scatter(x=ordered[date_col], y=ordered[target_col], name=str(target_col)))
    figure.add_vline(x=pd.Timestamp(start), line_dash="dash", line_color="#d62728")
    figure.update_layout(height=320, margin=dict(t=20, b=20), yaxis_title=str(target_col))
    return figure


def plot_impact(predictions: pd.DataFrame, start, target_name: str = "value") -> go.Figure:
    """Observed against counterfactual, the daily difference and its running total."""
    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        subplot_titles=(
            "Observed and counterfactual", "Difference per observation", "Cumulative difference",
        ),
    )
    x = predictions.index
    _band(figure, predictions, "prediction_lower", "prediction_upper", 1, True)
    figure.add_trace(go.Scatter(x=x, y=predictions["actual"], name="Observed", line=dict(color="#222")), row=1, col=1)
    figure.add_trace(
        go.Scatter(x=x, y=predictions["prediction"], name="Expected without campaign",
                   line=dict(color="#1f77b4", dash="dash")),
        row=1, col=1,
    )
    for row, column in ((2, "effect"), (3, "cum_effect")):
        _band(figure, predictions, f"{column}_lower", f"{column}_upper", row, False)
        figure.add_trace(
            go.Scatter(x=x, y=predictions[column], line=dict(color="#1f77b4"), showlegend=False,
                       name="Difference" if row == 2 else "Cumulative"),
            row=row, col=1,
        )
        figure.add_hline(y=0, line_color="#888", line_width=1, row=row, col=1)
    figure.add_vline(x=pd.Timestamp(start), line_dash="dash", line_color="#d62728")
    figure.update_yaxes(title_text=str(target_name), row=1, col=1)
    figure.update_layout(height=760, hovermode="x unified", legend=dict(orientation="h", y=1.08))
    return figure
