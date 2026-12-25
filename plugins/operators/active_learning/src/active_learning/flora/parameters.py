# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA sampling and prediction configuration."""

from typing import Annotated, Literal, Self

from pydantic import Field, PositiveInt, model_validator

from active_learning.pkh.parameters import (
    ActiveLearningAutoGluonParameters,
    PKHOperatorParameters,
)
from ado.core.operation.config import GenericOperatorParameters


class FLORAOperatorParameters(GenericOperatorParameters):
    """Configuration for FLORA selection, measurement, and final prediction."""  # noqa: DOC601, DOC603

    pilotSize: Annotated[
        PositiveInt,
        Field(description="Total pilot labels, including existing measurements."),
    ] = 5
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

    def predictor_parameters(self) -> PKHOperatorParameters:
        """Return these settings as the parameters of PKH's final predictor.

        Creating them checks the configured model families and imports their
        backends and AutoGluon, raising a ``ValueError`` when a check fails.

        Returns:
            PKH parameters with the same target, budget, seed, jobs, and final
            predictor settings.
        """
        return PKHOperatorParameters.model_validate(self.model_dump())

    @model_validator(mode="after")
    def validate_final_predictor(self) -> Self:
        """Check the final predictor settings when the parameters are created.

        The checks of :meth:`predictor_parameters` raise a ``ValueError`` for
        model families that cannot serve as regression base models and for
        backends that cannot be imported.

        Returns:
            The validated parameters.
        """
        self.predictor_parameters()
        return self

    @classmethod
    def example_configuration(cls) -> Self:
        """Return a minimal example for operator discovery.

        Returns:
            A minimal valid configuration.
        """
        return cls(targetOutput="objective", numberEntities=20)
