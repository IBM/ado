# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA sampling, measurement and final predictor configuration."""

import importlib.util
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from ado.core.operation.config import GenericOperatorParameters


class FLORAAutoGluonParameters(BaseModel):
    """Fit arguments for the optional final FLORA regressor.

    Attributes:
        model_config: Pydantic configuration that rejects unknown fields.
        presets: AutoGluon training preset.
        timeLimit: Training time limit in seconds.
        hyperparameters: AutoGluon model hyperparameters.
        numCpus: CPUs available to AutoGluon.
    """

    model_config = ConfigDict(extra="forbid")

    presets: Annotated[
        Literal["medium_quality", "good_quality", "high_quality", "best_quality"],
        Field(description="AutoGluon training preset."),
    ] = "medium_quality"
    timeLimit: Annotated[
        PositiveFloat,
        Field(
            serialization_alias="time_limit",
            allow_inf_nan=False,
            description="Training time limit in seconds.",
        ),
    ] = 60.0
    hyperparameters: Annotated[
        dict[str, Any] | None, Field(description="AutoGluon model hyperparameters.")
    ] = None
    numCpus: Annotated[
        PositiveInt,
        Field(
            strict=True,
            serialization_alias="num_cpus",
            description="CPUs available to AutoGluon.",
        ),
    ] = 1


class FLORAParameters(GenericOperatorParameters):
    """Settings for FLORA's pilot, log-tempered forest refits and final predictor.

    Attributes:
        model_config: Pydantic configuration that strips surrounding whitespace.
        pilotSize: Total pilot labels, including existing measurements.
        nEstimators: Trees in the sampling forest.
        minSamplesLeaf: Minimum training samples per sampling forest leaf.
        maxFeatures: Features per split: count, fraction, sqrt, log2, or null.
        criterion: Sampling forest split criterion.
        seed: Random seed for pilot, forests, and ties.
        nJobs: Parallel forest jobs; -1 uses all processors.
        targetOutput: Unique target name or qualified observed property.
        numberEntities: New entities to measure, including any pilot additions.
        outputDirectory: Output path, with _finalized appended.
        finalPredictor: Final predictor backend.
        autoGluon: Fit arguments when finalPredictor is autogluon.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    pilotSize: Annotated[
        PositiveInt,
        Field(
            strict=True,
            description="Total pilot labels, including existing measurements.",
        ),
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
        Literal["squared_error", "absolute_error", "friedman_mse", "poisson"],
        Field(description="Sampling forest split criterion."),
    ] = "squared_error"
    seed: Annotated[
        int,
        Field(ge=0, lt=2**32, description="Random seed for pilot, forests, and ties."),
    ] = 42
    nJobs: Annotated[
        Annotated[int, Field(le=-1)] | PositiveInt,
        Field(description="Parallel forest jobs; -1 uses all processors."),
    ] = -1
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
    outputDirectory: Annotated[
        str, Field(min_length=1, description="Output path, with _finalized appended.")
    ] = "flora_models"
    finalPredictor: Annotated[
        Literal["random_forest", "autogluon"],
        Field(description="Final predictor backend."),
    ] = "random_forest"
    autoGluon: Annotated[
        FLORAAutoGluonParameters | None,
        Field(description="Fit arguments when finalPredictor is autogluon."),
    ] = None

    @model_validator(mode="after")
    def validate_predictor_configuration(self) -> Self:
        """Validate and default arguments for the selected predictor backend.

        Returns:
            The validated parameters.

        Raises:
            ValueError: If AutoGluon is selected but not installed, or if AutoGluon
                parameters are given for the random_forest backend.
        """
        if self.finalPredictor == "autogluon":
            if (
                importlib.util.find_spec("autogluon") is None
                or importlib.util.find_spec("autogluon.tabular") is None
            ):
                raise ValueError(
                    "Install 'ado-active-learning[autogluon]' to use "
                    "finalPredictor='autogluon'."
                )
            self.autoGluon = self.autoGluon or FLORAAutoGluonParameters()
        elif self.autoGluon is not None:
            raise ValueError(
                "autoGluon parameters must not be provided for random_forest"
            )
        return self

    @classmethod
    def example_configuration(cls) -> Self:
        """Return a minimal example for operator discovery.

        Returns:
            A minimal valid configuration.
        """
        return cls(targetOutput="objective", numberEntities=20)
