"""
Factory for the two counterfactual models.
"""
from causal_impact_engine.data.data_loader import DataError
from causal_impact_engine.models.pymc_model import PyMCCausalModel
from causal_impact_engine.models.structural_model import StructuralModel

MODELS = {"structural": StructuralModel, "pymc": PyMCCausalModel}


class ModelFactory:
    """Create a model by name."""

    @staticmethod
    def model_class(model_type: str):
        try:
            return MODELS[model_type.lower()]
        except KeyError:
            raise DataError(f"Unknown model type '{model_type}'. Choose from: {', '.join(MODELS)}.")

    @staticmethod
    def create_model(model_type: str, **kwargs):
        return ModelFactory.model_class(model_type)(**kwargs)
