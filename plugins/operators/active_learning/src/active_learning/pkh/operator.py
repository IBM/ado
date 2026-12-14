# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Predictive Kernel Herding (PKH) characterize operator for ADO."""

import inspect
import logging

import numpy as np
import pandas as pd

from active_learning.pkh.data import (
    candidate_coordinates,
    candidate_entities,
    encode_feature_matrix,
    feature_frame,
    measured_labels,
    validate_candidate_space,
    validate_target_output,
    walk_measurement_labels,
)
from active_learning.pkh.parameters import PKHOperatorParameters
from active_learning.pkh.sampler import PKHState
from ado.core.datacontainer.resource import (
    DataContainer,
    DataContainerResource,
    TabularData,
)
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.metadata import ConfigurationMetadata
from ado.core.operation.config import FunctionOperationInfo
from ado.core.operation.operation import OperationException, OperationOutput
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResourceEventEnum,
    OperationResourceStatus,
)
from ado.modules.operators.collections import characterize_operation, explore
from ado.schema.observed_property import ObservedProperty

logger = logging.getLogger(__name__)

# AutoGluon's default holdout leaves only one training row with three labels.
_MIN_AUTOGLUON_LABELS = 4

# Request Ray where ado-core supports the option (added in 2.4.1 via PR #1673).
# Falls back to an empty dict on 2.4.0, where Ray is always started.
_RAY_OPTION = (
    {"requires_ray": True}
    if "requires_ray" in inspect.signature(characterize_operation).parameters
    else {}
)


def _complete_dataset(
    discovery_space: DiscoverySpace,
    parameters: PKHOperatorParameters,
    target: ObservedProperty,
    sampled_labels: dict[str, int | float | None],
) -> tuple[DataContainerResource, float | None]:
    """Complete the table with predictions and return it with the sample's MMD².

    The MMD² is None when fewer than two candidates have labels.

    Args:
        discovery_space: The finite space whose candidates the table covers.
        parameters: The PKH parameters.
        target: The observed property being predicted.
        sampled_labels: Labels read from the child walk, with None where the walk
            produced no finite target.

    Returns:
        The completed dataset and the sample's MMD².

    Raises:
        ValueError: If a sampled label is missing, the measurement budget is
            incomplete while candidates remain, or a prediction is not finite.
    """
    entities = candidate_entities(discovery_space)
    labels = measured_labels(discovery_space, target, entities)
    if missing := [
        identifier
        for identifier, label in sampled_labels.items()
        if label is None or identifier not in labels
    ]:
        raise ValueError(
            f"Missing finite target measurements for '{target.identifier}': "
            f"{', '.join(sorted(missing))}"
        )
    labels.update(
        (identifier, label)
        for identifier, label in sampled_labels.items()
        if label is not None
    )

    identifiers = [entity.identifier for entity in entities]
    measured = np.array([identifier in labels for identifier in identifiers])
    target_name = target.targetProperty.identifier
    coordinates = candidate_coordinates(entities)
    metadata = ConfigurationMetadata(name="PKH predictions")
    if len(labels) == len(entities):
        # The full pool has zero discrepancy with itself for any fitted forest.
        mmd_squared = 0.0 if len(labels) >= 2 else None
    else:
        if len(sampled_labels) < parameters.numberEntities:
            raise ValueError(
                "PKH measurement budget is incomplete: collected "
                f"{len(sampled_labels)} of {parameters.numberEntities} "
                "new entities while unmeasured candidates remain."
            )
        from active_learning.pkh.autogluon import predict_unmeasured

        frame = feature_frame(discovery_space, coordinates)
        frame.index = identifiers
        target_values = pd.Series(labels, dtype=float).reindex(identifiers)
        state = PKHState(
            encode_feature_matrix(frame),
            initial_measured_indices=np.flatnonzero(measured).tolist(),
            initial_labels=target_values[measured].tolist(),
            params=parameters,
        )
        state.fit_forest_and_histograms()
        mmd_squared = state.mmd_squared()
        predictions, predictor_metadata = predict_unmeasured(
            frame, target_values, target_name, parameters
        )
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite predictions for '{target.identifier}'.")
        labels.update(zip(frame.index[~measured], predictions.tolist(), strict=True))
        metadata.labels = predictor_metadata
    columns = {
        **coordinates,
        "entityIdentifier": identifiers,
        target_name: [labels[identifier] for identifier in identifiers],
        "is_predicted": (~measured).tolist(),
    }
    dataset = DataContainerResource(
        config=DataContainer(
            tabularData={"predictions": TabularData(data=columns)},
            metadata=metadata,
        )
    )
    return dataset, mmd_squared


def _output_after_sampling(
    walk: OperationOutput,
    discovery_space: DiscoverySpace,
    parameters: PKHOperatorParameters,
    target: ObservedProperty,
) -> OperationOutput:
    """Return the child operation, with the completed dataset and MMD² on success.

    Otherwise the output carries the failed status of the walk or of publication.

    Args:
        walk: The output of the child random walk.
        discovery_space: The finite space that was sampled.
        parameters: The PKH parameters.
        target: The observed property being predicted.

    Returns:
        The child operation, plus the dataset and MMD² when the walk and the
        publication both succeed.
    """  # noqa: DOC501, DOC503 - the ValueErrors raised in the try block are caught
    result = OperationOutput(resources=[walk.operation], exitStatus=walk.exitStatus)
    if walk.exitStatus.exit_state != OperationExitStateEnum.SUCCESS:
        return result

    try:
        sampled_labels = walk_measurement_labels(
            discovery_space, target, walk.operation.identifier
        )
        if len(sampled_labels) < walk.operation.metadata.get("entities_submitted", 0):
            raise ValueError("The child walk is missing measurement results.")
        dataset, mmd_squared = _complete_dataset(
            discovery_space, parameters, target, sampled_labels
        )
    except Exception as error:
        logger.exception("PKH could not publish the completed dataset")
        result.exitStatus = OperationResourceStatus(
            event=OperationResourceEventEnum.FINISHED,
            exit_state=OperationExitStateEnum.ERROR,
            message=f"PKH could not publish the completed dataset: {error}",
        )
        return result
    result.resources.append(dataset)
    if mmd_squared is not None:
        result.metadata["pkhMmdSquared"] = mmd_squared
    return result


@characterize_operation(
    name="pkh",
    configuration_model=PKHOperatorParameters,
    example_configuration=PKHOperatorParameters.example_configuration(),
    description=(
        "Predictive Kernel Herding (PKH) active learning characterization operator."
    ),
    version="0.1.0",
    **_RAY_OPTION,
)
def pkh(
    discoverySpace: DiscoverySpace,
    operationInfo: FunctionOperationInfo | None = None,
    *,
    parameters: PKHOperatorParameters,
) -> OperationOutput:
    """Measure entities with PKH and return the completed table for the finite space.

    Args:
        discoverySpace: The finite space to sample and complete.
        operationInfo: Information about the running operation, if any.
        parameters: The PKH parameters.

    Returns:
        The child random-walk operation and, on success, the completed dataset.

    Raises:
        ValueError: If the space or the budget cannot support the configured
            predictor.
        RuntimeError: If the ``random_walk`` operator is not available.
    """
    # Import lazily to avoid a circular import during plugin loading.
    from ado.modules.operators.randomwalk import (
        CustomSamplerConfiguration,
        RandomWalkParameters,
        SamplerModuleConf,
    )

    target = validate_target_output(parameters.targetOutput, discoverySpace)
    pool_size = validate_candidate_space(discoverySpace.entitySpace)
    attainable = parameters.numberEntities
    if attainable < pool_size:
        attainable += len(measured_labels(discoverySpace, target))
    if attainable < pool_size:
        if attainable < _MIN_AUTOGLUON_LABELS:
            raise ValueError(
                f"PKH requires at least {_MIN_AUTOGLUON_LABELS} target labels "
                f"for AutoGluon and can reach at most {attainable}."
            )
        from active_learning.pkh.autogluon import validate_knn_prediction

        validate_knn_prediction(parameters, attainable, discoverySpace.entitySpace)
    random_walk = explore.operators["random_walk"].function
    if random_walk is None:
        raise RuntimeError("The random_walk operator is not available.")
    sampling = RandomWalkParameters(
        batchSize=1,
        singleMeasurement=False,
        numberEntities=parameters.numberEntities,
        samplerConfig=CustomSamplerConfiguration(
            module=SamplerModuleConf(
                moduleName="active_learning.pkh.sampler",
                moduleClass="PKHSampleSelector",
            ),
            parameters=parameters,
        ),
    )
    # Describe the nested walk with its own metadata and keep the other fields.
    walk_info = (operationInfo or FunctionOperationInfo()).model_copy(
        update={
            "metadata": ConfigurationMetadata(
                name="PKH sampling",
                description="Measures the entities that PKH selects.",
            )
        }
    )
    try:
        walk = random_walk(discoverySpace, walk_info, parameters=sampling)
    except OperationException as error:
        return OperationOutput(
            resources=[error.operation],
            exitStatus=next(
                status
                for status in reversed(error.operation.status)
                if status.event == OperationResourceEventEnum.FINISHED
            ),
        )
    return _output_after_sampling(walk, discoverySpace, parameters, target)
