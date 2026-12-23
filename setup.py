"""Editable install: pip install -e ."""
from pathlib import Path

from setuptools import find_packages, setup

requirements = [
    line.strip()
    for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="causal_impact_engine",
    version="0.2.0",
    description="Did the campaign work? Counterfactual forecasting for sales time series.",
    url="https://github.com/krishna-1230/causal_impact",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=requirements,
)
