# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""PKH sampling and prediction configuration."""

import importlib
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)

from ado.core.operation.config import GenericOperatorParameters

ModelSettings = Annotated[
    list[dict[str, Any]],
    BeforeValidator(
        lambda value: [value] if isinstance(value, dict) else value,
        json_schema_input_type=dict[str, Any] | list[dict[str, Any]],
    ),
    Field(min_length=1),
]

_MODEL_BACKENDS = {"CAT": "catboost", "GBM": "lightgbm", "XGB": "xgboost"}
_BASE_REGRESSORS = {"DUMMY", "KNN", "LR", "RF", "XT", *_MODEL_BACKENDS}


class ActiveLearningAutoGluonParameters(BaseModel):
    """Fit arguments for AutoGluon's final predictor.

    Attributes:
        model_config: Pydantic configuration that rejects unknown fields.
        presets: AutoGluon training preset.
        timeLimit: Time limit in seconds for the initial validation fit.
        hyperparameters: AutoGluon hyperparameters by model family.
    """

    model_config = ConfigDict(extra="forbid")

    presets: Annotated[
        Literal["medium_quality", "good_quality", "high_quality", "best_quality"],
        Field(description="AutoGluon training preset."),
    ] = "medium_quality"
    timeLimit: Annotated[
        PositiveInt,
        Field(description="Time limit in seconds for the initial validation fit."),
    ] = 60
    hyperparameters: Annotated[
        dict[str, ModelSettings] | None,
        Field(min_length=1, description="AutoGluon hyperparameters by model family."),
    ] = None


class PKHOperatorParameters(GenericOperatorParameters):
    """Configuration for PKH selection, measurement, and final prediction.

    Attributes:
        pilotSize: Total pilot labels, including existing measurements.
        epochLength: Measurements between sampling forest refits.
        nEstimators: Trees in the sampling forest.
        minSamplesLeaf: Minimum training samples per sampling forest leaf.
        maxFeatures: Features per split: count, fraction, sqrt, log2, or null.
        criterion: Sampling forest split criterion.
        seed: Random seed for pilot, forests, and ties.
        nJobs: CPU jobs for the sampling forest and final predictor.
        targetOutput: Unique target name or qualified observed property.
        numberEntities: New entities to measure, including any pilot additions.
        finalPredictor: Whether to use only Random Forest models or let
            AutoGluon select a model by validation RMSE.
        autoGluon: AutoGluon fit options for completing the prediction table.
    """

    pilotSize: Annotated[
        PositiveInt,
        Field(description="Total pilot labels, including existing measurements."),
    ] = 5
    epochLength: Annotated[
        PositiveInt, Field(description="Measurements between sampling forest refits.")
    ] = 10
    nEstimators: Annotated[
        PositiveInt, Field(description="Trees in the sampling forest.")
    ] = 100
    minSamplesLeaf: Annotated[
        PositiveInt,
        Field(description="Minimum training samples per sampling forest leaf."),
    ] = 2
    maxFeatures: Annotated[
        Literal["sqrt", "log2"]
        | Annotated[int, Field(ge=1)]
        | Annotated[float, Field(gt=0, le=1)]
        | None,
        Field(description="Features per split: count, fraction, sqrt, log2, or null."),
    ] = "sqrt"
    criterion: Annotated[
        Literal["squared_error", "absolute_error", "poisson"],
        Field(description="Sampling forest split criterion."),
    ] = "squared_error"
    seed: Annotated[
        int | None,
        Field(ge=0, lt=2**32, description="Random seed for pilot, forests, and ties."),
    ] = 42
    nJobs: Annotated[
        Annotated[int, Field(le=-1)] | PositiveInt,
        Field(
            description=(
                "CPU jobs for the sampling forest and final predictor. "
                "Use -1 for all processors."
            )
        ),
    ] = 1
    targetOutput: Annotated[
        str,
        Field(
            min_length=1,
            description="Unique target name or qualified observed property.",
        ),
    ]
    numberEntities: Annotated[
        PositiveInt,
        Field(description="New entities to measure, including any pilot additions."),
    ]
    finalPredictor: Annotated[
        Literal["random_forest", "autogluon"],
        Field(
            description=(
                "random_forest uses only AutoGluon Random Forest models. "
                "autogluon selects a model by validation RMSE using the chosen preset "
                "or the families in autoGluon.hyperparameters."
            )
        ),
    ] = "random_forest"
    autoGluon: Annotated[
        ActiveLearningAutoGluonParameters,
        Field(
            default_factory=ActiveLearningAutoGluonParameters,
            description="AutoGluon fit options for completing the prediction table.",
        ),
    ]

    @model_validator(mode="after")
    def validate_predictor_configuration(self) -> Self:
        """Require applicable regression variants for the selected predictor mode.

        Returns:
            The validated parameters.

        Raises:
            ValueError: If the configured model families or their variants cannot
                serve as regression base models for the selected predictor.
        """
        configured = self.autoGluon.hyperparameters
        if not configured:
            return self
        if self.finalPredictor == "random_forest" and configured.keys() != {"RF"}:
            raise ValueError("random_forest accepts only RF hyperparameters.")
        if invalid := configured.keys() - _BASE_REGRESSORS:
            raise ValueError(
                "Unsupported AutoGluon model families for PKH regression: "
                f"{', '.join(sorted(invalid))}. Choose from "
                f"{', '.join(sorted(_BASE_REGRESSORS))}."
            )
        for family, variants in configured.items():
            for variant in variants:
                model_args = variant.get("ag_args", {})
                if not isinstance(model_args, dict):
                    raise ValueError(f"{family} ag_args must be a mapping.")
                if "model_type" in model_args:
                    raise ValueError(
                        f"{family} uses its family key as the model type. Remove "
                        "ag_args.model_type."
                    )
                problem_types = model_args.get("problem_types", ("regression",))
                if (
                    not isinstance(problem_types, (list, tuple, set))
                    or "regression" not in problem_types
                ):
                    raise ValueError(f"{family} problem_types must include regression.")
                if not model_args.get("valid_base", True):
                    raise ValueError(f"{family} must be available as a base model.")
        return self

    def prediction_hyperparameters(self) -> dict[str, ModelSettings] | None:
        """Return explicit model settings, or None to use the preset's models.

        When no families are configured for ``random_forest``, return
        ``{"RF": [{}]}``. Every ``CAT`` variant defaults ``allow_const_label`` to
        True, unless the variant sets it.

        Returns:
            The model settings by family, or None when AutoGluon should choose.
        """
        configured = self.autoGluon.hyperparameters
        if self.finalPredictor == "autogluon" and configured is None:
            return None
        models = dict(configured or {"RF": [{}]})
        if "CAT" in models:
            # In a small training split all target values can be equal.
            models["CAT"] = [
                {"allow_const_label": True} | variant for variant in models["CAT"]
            ]
        return models

    @model_validator(mode="after")
    def validate_autogluon_installation(self) -> Self:
        """Import the backend of each configured model family and AutoGluon.

        Returns:
            The validated parameters.

        Raises:
            ValueError: If a backend or AutoGluon cannot be imported.
        """
        families = self.prediction_hyperparameters() or {}
        backends = [
            _MODEL_BACKENDS[name] for name in families if name in _MODEL_BACKENDS
        ]
        for module in [*backends, "autogluon.tabular"]:
            try:
                importlib.import_module(module)
            except (ImportError, OSError, ValueError) as error:
                raise ValueError(
                    f"PKH prediction could not load {module}. Install the "
                    f"'autogluon' extra of ado-active-learning: {error}"
                ) from error
        return self

    @classmethod
    def example_configuration(cls) -> Self:
        """Return a minimal example for operator discovery.

        Returns:
            A minimal valid configuration.
        """
        return cls(targetOutput="objective", numberEntities=20)
