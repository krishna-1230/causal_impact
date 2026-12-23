"""
The two synthetic sample datasets offered by the app.
"""
import numpy as np
import pandas as pd

from causal_impact_engine.data.data_generator import DataGenerator


class SampleData:
    """Synthetic demonstration datasets with a known effect."""

    @staticmethod
    def get_marketing_campaign_data(random_seed: int = 42) -> pd.DataFrame:
        """Synthetic sales; a campaign from 2022-04-01 adds 150 a day (about 13%)."""
        return DataGenerator.generate_marketing_campaign_data(random_seed=random_seed)

    @staticmethod
    def get_ecommerce_data(random_seed: int = 42) -> pd.DataFrame:
        """Synthetic daily revenue; a site redesign on 2022-04-01 that does nothing."""
        rng = np.random.default_rng(random_seed)
        dates = pd.date_range(start="2022-01-01", end="2022-05-15")
        n = len(dates)

        demand = np.zeros(n)
        for t in range(1, n):
            demand[t] = 0.8 * demand[t - 1] + rng.normal(0, 0.6)
        market_index = 100 + 5 * demand + rng.normal(0, 1, n)
        competitor_price = 40 + rng.normal(0, 0.8, n)
        weekend = 0.25 * (dates.dayofweek >= 5)
        revenue = 5000 * (1 + weekend + 0.04 * demand) + 60 * (competitor_price - 40)
        revenue += rng.normal(0, 180, n)

        return pd.DataFrame({
            "date": dates,
            "revenue": revenue.round(2),
            "market_index": market_index.round(2),
            "competitor_price": competitor_price.round(2),
            "redesign": (dates >= pd.to_datetime("2022-04-01")).astype(int),
        })
