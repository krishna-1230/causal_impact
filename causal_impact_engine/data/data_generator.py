"""
Synthetic time series with a known causal effect. Nothing here is real data.
"""
from typing import List, Optional

import numpy as np
import pandas as pd


class DataGenerator:
    """Generate synthetic time series data with causal effects."""
    
    @staticmethod
    def generate_synthetic_data(
        pre_period_days: int = 90,
        post_period_days: int = 30,
        intervention_date: str = "2023-01-01",
        effect_size: float = 0.2,
        trend: float = 0.01,
        seasonality: bool = True,
        noise_level: float = 0.1,
        covariates_count: int = 2,
        covariate_effects: Optional[List[float]] = None,
        random_seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate synthetic time series data with a causal effect.
        
        Args:
            pre_period_days: Number of days in pre-intervention period
            post_period_days: Number of days in post-intervention period
            intervention_date: Date of intervention as string (YYYY-MM-DD)
            effect_size: Size of causal effect as proportion of pre-intervention mean
            trend: Daily trend coefficient
            seasonality: Whether to include weekly seasonality
            noise_level: Standard deviation of random noise
            covariates_count: Number of covariates to generate
            covariate_effects: List of coefficients for covariates
            random_seed: Random seed for reproducibility
            
        Returns:
            DataFrame with synthetic time series data
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            
        # Set default covariate effects if not provided
        if covariate_effects is None:
            covariate_effects = [0.5, -0.3] + [0.0] * (covariates_count - 2)
        
        # Ensure we have the right number of covariate effects
        if len(covariate_effects) < covariates_count:
            covariate_effects = covariate_effects + [0.0] * (covariates_count - len(covariate_effects))
        elif len(covariate_effects) > covariates_count:
            covariate_effects = covariate_effects[:covariates_count]
        
        # Generate dates
        total_days = pre_period_days + post_period_days
        intervention_date_dt = pd.to_datetime(intervention_date)
        start_date = intervention_date_dt - pd.Timedelta(days=pre_period_days)
        dates = [start_date + pd.Timedelta(days=i) for i in range(total_days)]
        
        # Generate time index and intervention indicator
        time_idx = np.arange(total_days)
        intervention = np.zeros(total_days)
        intervention[pre_period_days:] = 1
        
        # Generate covariates
        covariates = {}
        for i in range(covariates_count):
            # Generate with some autocorrelation
            x = np.zeros(total_days)
            x[0] = np.random.normal(0, 1)
            for t in range(1, total_days):
                x[t] = 0.8 * x[t-1] + 0.2 * np.random.normal(0, 1)
            covariates[f"x{i+1}"] = x
        
        # Calculate covariate contribution
        covariate_contribution = np.zeros(total_days)
        for i, effect in enumerate(covariate_effects):
            covariate_contribution += effect * covariates[f"x{i+1}"]
        
        # Generate trend component
        trend_component = trend * time_idx
        
        # Generate seasonal component (weekly seasonality)
        if seasonality:
            days_of_week = np.array([d.dayofweek for d in dates])
            seasonal_component = 0.1 * np.sin(2 * np.pi * days_of_week / 7)
        else:
            seasonal_component = np.zeros(total_days)
        
        # Generate baseline (without intervention effect)
        baseline = 10 + trend_component + seasonal_component + covariate_contribution
        
        # Add intervention effect
        pre_mean = np.mean(baseline[:pre_period_days])
        intervention_effect = effect_size * pre_mean * intervention
        
        # Add noise
        noise = np.random.normal(0, noise_level * pre_mean, total_days)
        
        # Generate final time series
        y = baseline + intervention_effect + noise
        
        # Create DataFrame
        data = pd.DataFrame({
            "date": dates,
            "y": y,
            "intervention": intervention,
        })
        
        # Add covariates to DataFrame
        for i in range(covariates_count):
            data[f"x{i+1}"] = covariates[f"x{i+1}"]
        
        return data
    
    @staticmethod
    def generate_marketing_campaign_data(
        start_date: str = "2022-01-01",
        end_date: str = "2022-05-15",
        campaign_date: str = "2022-04-01",
        campaign_effect: float = 0.15,
        baseline_sales: float = 1000,
        random_seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Synthetic daily sales with a campaign that adds campaign_effect * baseline_sales.

        search_interest and control_region_sales follow market demand and are
        not touched by the campaign, so they are valid covariates. web_traffic
        and ad_spend are moved by the campaign and are included to show what a
        covariate must not look like.
        """
        rng = np.random.default_rng(random_seed)
        dates = pd.date_range(start=start_date, end=end_date)
        n = len(dates)
        campaign = (dates >= pd.to_datetime(campaign_date)).astype(float)

        demand = np.zeros(n)
        for t in range(1, n):
            demand[t] = 0.85 * demand[t - 1] + rng.normal(0, 0.5)
        search_interest = 50 + 6 * demand + rng.normal(0, 2, n)
        control_region_sales = baseline_sales * (0.8 + 0.05 * demand) + rng.normal(0, 15, n)

        weekday = np.array([-0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.15])[dates.dayofweek]
        trend = 0.0015 * np.arange(n)
        sales = baseline_sales * (1 + trend + weekday + 0.05 * demand + campaign_effect * campaign)
        sales += rng.normal(0, 0.03 * baseline_sales, n)

        web_traffic = (100 + 5 * demand + rng.normal(0, 3, n)) * (1 + 0.3 * campaign)
        ad_spend = 50 * (1 + 2 * campaign) * rng.normal(1, 0.1, n)

        return pd.DataFrame({
            "date": dates,
            "sales": sales,
            "search_interest": search_interest,
            "control_region_sales": control_region_sales,
            "web_traffic": web_traffic,
            "ad_spend": ad_spend,
            "campaign": campaign.astype(int),
        })
