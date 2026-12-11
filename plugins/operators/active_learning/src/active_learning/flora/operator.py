# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA characterize operator for ADO."""

import contextlib
import datetime as dt
import logging
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from active_learning.flora.data import encode_feature_matrix, measured_labels
from active_learning.flora.parameters import FLORAParameters
from active_learning.flora.sampler import build_forest
from active_learning.pkh.data import (
    candidate_entities,
    validate_candidate_space,
    validate_target_output,
)
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.config import FunctionOperationInfo
from ado.core.operation.operation import OperationException, OperationOutput
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResourceEventEnum,
)
from ado.modules.operators.collections import characterize_operation, explore
from ado.schema.observed_property import ObservedProperty

if TYPE_CHECKING:
    from autogluon.tabular import TabularPredictor

logger = logging.getLogger(__name__)

FLORA_VERSION = "0.1.0"
# AutoGluon's default holdout leaves only one training row with three labels.
_MIN_AUTOGLUON_LABELS = 4


class FLORAPredictorMetadata(BaseModel):
    """Describe the saved FLORA predictor.

    Attributes:
        model_config: Pydantic configuration that rejects unknown fields.
        backend: The final predictor backend.
        targetOutput: The modelled target property.
        featureNames: The feature columns, in model order.
        categoricalColumns: The feature columns treated as categorical.
        measuredCount: The number of measured entities used for training.
        createdTimestamp: When the predictor was written, in ISO 8601 format.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Annotated[Literal["random_forest", "autogluon"], Field()]
    targetOutput: Annotated[str, Field()]
    featureNames: Annotated[list[str], Field()]
    categoricalColumns: Annotated[list[str], Field()]
    measuredCount: Annotated[int, Field(ge=0)]
    createdTimestamp: Annotated[str, Field()]


class PredictorExport:
    """Fit a predictor and write its artifacts for the measured candidate pool.

    Refresh the target values and check that the measurement budget was met.

    Args:
        discovery_space: The space whose candidates are modelled.
        target: The observed property to predict.
        parameters: The FLORA parameters.
        directory: Where to write the predictor artifacts.
        sampled_identifiers: Identifiers of the entities this operation measured.

    Raises:
        ValueError: If a sampled entity lacks a finite target measurement, there
            are too few labels for the predictor, or the measurement budget is
            incomplete while unmeasured candidates remain.
    """

    def __init__(
        self,
        discovery_space: DiscoverySpace,
        target: ObservedProperty,
        parameters: FLORAParameters,
        directory: Path,
        sampled_identifiers: set[str],
    ) -> None:
        entities = candidate_entities(discovery_space)
        labels = measured_labels(discovery_space, target, entities)
        if missing := sampled_identifiers.difference(labels):
            raise ValueError(
                f"Missing finite target measurements for '{target.identifier}': "
                f"{', '.join(sorted(missing))}"
            )
        self.frame, self.features, self.encoder = encode_feature_matrix(
            discovery_space, entities
        )
        self.frame.index = [entity.identifier for entity in entities]
        self.labels = pd.Series(labels, dtype=float).reindex(self.frame.index)
        self.measured = self.labels.notna().to_numpy()
        measured_count = int(self.measured.sum())
        if (
            parameters.finalPredictor == "autogluon"
            and measured_count < _MIN_AUTOGLUON_LABELS
        ):
            raise ValueError(
                f"AutoGluon requires at least {_MIN_AUTOGLUON_LABELS} target labels "
                f"and collected {measured_count}."
            )
        if measured_count == 0:
            raise ValueError(f"No completed measurements for '{target.identifier}'.")
        if (
            len(sampled_identifiers) < parameters.numberEntities
            and not self.measured.all()
        ):
            raise ValueError(
                "Measurement budget is incomplete: collected "
                f"{len(sampled_identifiers)} of {parameters.numberEntities} new entities "
                "while unmeasured candidates remain."
            )
        self.target_name = target.targetProperty.identifier
        self.parameters = parameters
        self.directory = directory

    def fit_autogluon(self) -> "TabularPredictor":
        """Fit and save the regression model on the measured rows of the feature frame.

        Returns:
            The fitted AutoGluon predictor.
        """
        from autogluon.tabular import TabularPredictor

        training = self.frame.loc[self.measured].copy()
        training[self.target_name] = self.labels[self.measured]
        training = training.astype(
            dict.fromkeys(training.select_dtypes("number"), float)
        )
        model = TabularPredictor(
            label=self.target_name,
            problem_type="regression",
            path=str(self.directory / "autogluon"),
            verbosity=1,
            learner_kwargs={"random_state": self.parameters.seed},
        )
        options = self.parameters.autoGluon
        model.fit(
            train_data=training,
            **options.model_dump(by_alias=True, exclude_none=True),
        )
        return model

    def save_forest(self) -> Pipeline:
        """Fit a forest on all measured labels and save it with its encoder.

        Returns:
            The pipeline of the encoder and the forest.
        """
        forest = build_forest(self.parameters, self.parameters.seed).fit(
            self.features[self.measured], self.labels[self.measured]
        )
        model = Pipeline([("features", self.encoder), ("forest", forest)])
        with (self.directory / "model.pkl").open("wb") as model_file:
            pickle.dump(model, model_file, protocol=5)
        return model

    def save_predictions(self, model: "Pipeline | TabularPredictor") -> None:
        """Write full-space predictions and the predictor metadata.

        Args:
            model: The fitted model that predicts the unmeasured entities.
        """
        table = self.frame.assign(entityIdentifier=self.frame.index)
        table[self.target_name] = self.labels
        table["is_predicted"] = ~self.measured
        if (~self.measured).any():
            table.loc[~self.measured, self.target_name] = np.asarray(
                model.predict(self.frame.loc[~self.measured])
            )
        table.to_csv(self.directory / "combined_predictions.csv", index=False)
        metadata = FLORAPredictorMetadata(
            backend=self.parameters.finalPredictor,
            targetOutput=self.target_name,
            featureNames=self.frame.columns.tolist(),
            categoricalColumns=self.frame.select_dtypes(
                include="category"
            ).columns.tolist(),
            measuredCount=int(self.measured.sum()),
            createdTimestamp=dt.datetime.now(dt.UTC).isoformat(),
        )
        (self.directory / "metadata.json").write_text(
            metadata.model_dump_json(indent=2)
        )


def _finalize_model(export: PredictorExport, parameters: FLORAParameters) -> None:
    """Train the chosen final predictor on all available FLORA labels and save it.

    Args:
        export: The measured pool and output location.
        parameters: The FLORA parameters.
    """
    if parameters.finalPredictor == "autogluon":
        model = export.fit_autogluon()
    else:
        model = export.save_forest()
    export.save_predictions(model)


def _check_autogluon_budget(
    discovery_space: DiscoverySpace,
    parameters: FLORAParameters,
    target: ObservedProperty,
    pool_size: int,
) -> None:
    """Require enough labels for AutoGluon's training and validation split.

    Args:
        discovery_space: The space to sample.
        parameters: The FLORA parameters.
        target: The observed property to predict.
        pool_size: The number of candidates in the space.

    Raises:
        ValueError: If the budget and existing labels cannot reach the minimum.
    """
    attainable = parameters.numberEntities
    if attainable < _MIN_AUTOGLUON_LABELS:
        attainable += len(
            measured_labels(
                discovery_space, target, candidate_entities(discovery_space)
            )
        )
    attainable = min(attainable, pool_size)
    if attainable < _MIN_AUTOGLUON_LABELS:
        raise ValueError(
            f"AutoGluon requires at least {_MIN_AUTOGLUON_LABELS} target labels "
            f"and can reach at most {attainable} with this budget and space."
        )


@characterize_operation(
    name="flora",
    configuration_model=FLORAParameters,
    example_configuration=FLORAParameters.example_configuration(),
    description="Selects entities using disagreement between Random Forest predictions.",
    version=FLORA_VERSION,
    requires_ray=True,
)
def flora(
    discoverySpace: DiscoverySpace,
    operationInfo: FunctionOperationInfo | None = None,
    *,
    parameters: FLORAParameters,
) -> OperationOutput:
    """Collect measurements with FLORA and save a final predictor of the target property.

    Args:
        discoverySpace: The finite space to sample.
        operationInfo: Information about the running operation, if any.
        parameters: The FLORA parameters.

    Returns:
        The child random-walk operation.

    Raises:
        ValueError: If the space or the budget cannot support the configured
            predictor.
        RuntimeError: If the ``random_walk`` operator is not available.
    """  # noqa: DOC503 - the ValueErrors are raised by the validation helpers
    # Import lazily to avoid a circular import during plugin loading.
    from ado.modules.operators.randomwalk import (
        CustomSamplerConfiguration,
        RandomWalkParameters,
        SamplerModuleConf,
    )

    target = validate_target_output(parameters.targetOutput, discoverySpace)
    pool_size = validate_candidate_space(discoverySpace.entitySpace)
    if parameters.finalPredictor == "autogluon":
        _check_autogluon_budget(discoverySpace, parameters, target, pool_size)
    random_walk = explore.operators["random_walk"].function
    if random_walk is None:
        raise RuntimeError("The random_walk operator is not available.")
    base_directory = Path(parameters.outputDirectory).expanduser().resolve()
    final_directory = base_directory.with_name(f"{base_directory.name}_finalized")
    final_directory.mkdir(parents=True, exist_ok=False)
    sampling = RandomWalkParameters(
        batchSize=1,
        singleMeasurement=False,
        numberEntities=parameters.numberEntities,
        samplerConfig=CustomSamplerConfiguration(
            module=SamplerModuleConf(
                moduleName="active_learning.flora.sampler",
                moduleClass="FLORASampleSelector",
            ),
            parameters=parameters,
        ),
    )
    try:
        try:
            walk = random_walk(discoverySpace, operationInfo, parameters=sampling)
        except OperationException as error:
            return OperationOutput(
                resources=[error.operation],
                exitStatus=next(
                    status
                    for status in reversed(error.operation.status)
                    if status.event == OperationResourceEventEnum.FINISHED
                ),
            )
        result = OperationOutput(resources=[walk.operation], exitStatus=walk.exitStatus)
        if walk.exitStatus.exit_state == OperationExitStateEnum.SUCCESS:
            sampled = discoverySpace.sample_store.entity_identifiers_in_operations(
                walk.operation.identifier
            )
            _finalize_model(
                PredictorExport(
                    discoverySpace, target, parameters, final_directory, sampled
                ),
                parameters,
            )
            logger.info("Saved model and predictions to %s", final_directory)
        return result
    finally:
        with contextlib.suppress(OSError):
            final_directory.rmdir()
