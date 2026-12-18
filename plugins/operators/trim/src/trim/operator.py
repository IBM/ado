# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import logging
import os

from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.config import FunctionOperationInfo
from ado.core.operation.operation import OperationOutput
from ado.modules.operators.collections import characterize_operation
from trim.samplers.no_priors_utils import get_source_and_target
from trim.trim_pydantic import (
    NoPriorsParametersInternal,
    TrimOperatorParameters,
    TrimSamplerParameters,
    TrimSamplerParametersInternal,
)  # Importing this way works when the package is installed
from trim.utils.logging_utils import (
    log_and_save_characterization,
    log_unable_to_proceed_with_iterative_modeling_and_raise_error,
)

logger_trim = logging.getLogger(__name__)


def validate_targetOutput(
    params: "TrimOperatorParameters",
    discoverySpace: DiscoverySpace,
) -> "TrimOperatorParameters":
    """Resolve and validate ``params.targetOutput`` against the measurement space.

    ``targetOutput`` must be the bare *target property identifier* (e.g.
    ``"pressure"``) because ``get_source_and_target`` calls
    ``matchingEntitiesTable(property_type="target")`` which keys columns by
    ``targetProperty.identifier``.

    If the user supplied the fully-qualified *observed property identifier*
    (e.g. ``"calculate_pressure_ideal_gas-pressure"``) this function silently
    rewrites ``params.targetOutput`` to the bare form.

    Args:
        params: Validated ``TrimParameters``.
        discoverySpace: The discovery space being characterised.

    Returns:
        ``params`` with ``targetOutput`` set to the bare target property identifier.

    Raises:
        ValueError: When ``targetOutput`` does not match any observed property,
            is ambiguous, or when the discoverySpace does not contain exactly 1
            experimentReference.
    """
    num_exps = len(discoverySpace.measurementSpace.experimentReferences)
    if num_exps != 1:
        raise ValueError(
            "The discoverySpace must contain exactly 1 experiment but it contains "
            f"{num_exps} experiments instead."
        )

    observed_properties = discoverySpace.measurementSpace.observedProperties

    # Already a bare target property identifier — validate it exists.
    if params.targetOutput in {
        op.targetProperty.identifier for op in observed_properties
    }:
        return params

    # Try to resolve from a fully-qualified observed property identifier.
    matches = [op for op in observed_properties if op.identifier == params.targetOutput]

    if len(matches) == 1:
        resolved = matches[0].targetProperty.identifier
        logger_trim.info(
            f"targetOutput '{params.targetOutput}' resolved to bare target property "
            f"identifier '{resolved}'."
        )
        params.targetOutput = resolved
        return params

    if len(matches) == 0:
        valid = sorted({op.targetProperty.identifier for op in observed_properties})
        raise ValueError(
            f"targetOutput '{params.targetOutput}' does not match any observed "
            f"property in the measurement space. "
            f"Valid target property identifiers are: {valid}"
        )

    # len(matches) > 1: should not happen since observed property identifiers are unique.
    candidates = sorted(op.targetProperty.identifier for op in matches)
    raise ValueError(
        f"targetOutput '{params.targetOutput}' is ambiguous. Candidates: {candidates}"
    )


@characterize_operation(
    name="trim",
    configuration_model=TrimOperatorParameters,
    example_configuration=TrimOperatorParameters.example_configuration(),
    description="""
                Trim is used to characterise a Discovery space.
                In its first implementation it starts from a space,
                Retrieves all measured entities from the entity source and samples the others following a certain order.
                If the number of measured entity is too small, Trim instantiates a no-priors characterization operation.
                """,
    version="2.3.6",
    requires_ray=True,
)
def trim(
    discoverySpace: DiscoverySpace,
    operationInfo: FunctionOperationInfo | None = None,
    *,
    parameters: TrimOperatorParameters,
) -> OperationOutput:
    """
    Execute the TRIM (Transfer Refined Iterative Modeling) operation on a discovery space.

    TRIM characterizes a discovery space by first ensuring sufficient measured entities exist,
    then performing iterative modeling to sample additional entities in an informed order.
    If insufficient data exists, it runs a no-priors characterization first.

    Args:
        discoverySpace: The discovery space to characterize
        operationInfo: Optional operation metadata
        parameters: TrimParameters for this operation

    Returns:
        OperationOutput containing the operation resources and metadata

    Raises:
        RuntimeError: If the random_walk operator has no registered function.
        ValueError: If batchSize is not 1 or targetOutput validation fails.
    """
    # Ensure LOGLEVEL env var reflects the current root logger level so that
    # any Ray actors spawned by nested operations (e.g. random_walk) inherit it
    # via configure_logging().  logging.basicConfig() is a no-op here because
    # ado's configure_logging() has already attached a handler to the root logger.
    os.environ["LOGLEVEL"] = logging.getLevelName(logging.getLogger().level)

    # Lazy import to avoid circular import issues during plugin loading
    from ado.modules.operators.collections import explore
    from ado.modules.operators.random_walk import (
        CustomSamplerConfiguration,
        RandomWalkParameters,
        SamplerModuleConf,
    )

    random_walk = explore.operators["random_walk"].function
    if random_walk is None:
        raise RuntimeError("The random_walk operator has no registered function")

    params = parameters

    if params.noPriorParameters.batchSize != 1:
        raise ValueError(
            f"TRIM requires batchSize=1 for the no-priors sampler, got {params.noPriorParameters.batchSize}"
        )

    # VV: This validates the targetOutput and also converts it to "bare" format,
    # compatible with retrieving the "target" properties in a space.
    params = validate_targetOutput(params, discoverySpace)

    # Inject the model save paths into tabularPredictorArgs so that every
    # TabularPredictor instantiation downstream can simply unpack
    # **tabularPredictorArgs without specifying path= explicitly.
    for arg_name, args_obj, path in (
        ("autoGluonArgs", params.autoGluonArgs, params.outputDirectory),
        (
            "finalModelAutoGluonArgs",
            params.finalModelAutoGluonArgs,
            (params.outputDirectory or "") + "_finalized",
        ),
    ):
        if "path" in args_obj.tabularPredictorArgs:
            logger_trim.warning(
                f"{arg_name}.tabularPredictorArgs already contains a 'path' key; "
                "it will be overwritten by TRIM's outputDirectory."
            )
        args_obj.tabularPredictorArgs["path"] = path

    logger_trim.info(
        "Transfer Refined Iterative Modeling starts."
        f"Target variable = {params.targetOutput}"
    )
    logger_trim.info(f"Parameters are {params}")

    # Checks if the source space has been already characterized appropriately
    source_df, target_df = get_source_and_target(
        discoverySpace, params.targetOutput, log_string="First query"
    )
    initial_source_space_size = len(source_df)

    op_output_characterization_no_prior = OperationOutput.model_validate(
        {
            "metadata": {
                "skipping operation": f"Prior source space characterization: {len(source_df)} sample. Minimal sample size: {params.samplingBudget.minPoints}"
            }
        }
    )

    if logger_trim.isEnabledFor(logging.DEBUG):
        log_and_save_characterization(source_df, target_df)

    if len(source_df) < params.samplingBudget.minPoints:
        logger_trim.warning(
            f"Only {len(source_df)} points in the source space.\n"
            "Starting with no-prior characterization operation, "
            f"it will sample {params.samplingBudget.minPoints - len(source_df)} points.\n"
            f"Note: Trim sampler has been called with a minimum budget of {params.samplingBudget.minPoints} points."
        )

        # Use random-walk with no-priors sampler instead of direct operator call
        no_priors_module = SamplerModuleConf(
            moduleClass="NoPriorsSampleSelector",
            moduleName="trim.samplers.no_priors_sampler",
        )

        # VV: Propagate additional parameters to the NoPrior sampler that we don't want to store in the SampleStore
        noPriorsParams = params.noPriorParameters.model_dump()
        noPriorsParams["targetOutput"] = params.targetOutput
        noPriorsParams["missingTargetMeasurements"] = (
            params.missingTargetMeasurements.model_dump()
        )
        noPriorsParams["samples"] = params.samplingBudget.minPoints - len(source_df)
        noPriorsParams = NoPriorsParametersInternal.model_validate(noPriorsParams)

        no_priors_sampler_config = CustomSamplerConfiguration(
            module=no_priors_module,
            parameters=noPriorsParams,
        )

        no_priors_rwparams = RandomWalkParameters(
            samplerConfig=no_priors_sampler_config,
            batchSize=params.noPriorParameters.batchSize,
            # VV: The RandomWalk attempts to draw all Entities, the Sampler decides when
            # it has drawn enough samples
            numberEntities="all",
            singleMeasurement=True,
        )

        op_output_characterization_no_prior = random_walk(
            discoverySpace=discoverySpace,
            operationInfo=FunctionOperationInfo.model_validate(
                {
                    "metadata": {
                        "completed operation": "Characterization with no priors",
                        "summary of collected data": f"No-priors characterization will sample {params.samplingBudget.minPoints - len(source_df)} points with the required property {params.targetOutput}. Minimal sample size: {params.samplingBudget.minPoints}",
                    },
                    "actuatorConfigurationIdentifiers": (
                        operationInfo.actuatorConfigurationIdentifiers
                        if operationInfo
                        else []
                    ),
                }
            ),
            parameters=no_priors_rwparams,
        )

        source_df, target_df = get_source_and_target(
            discoverySpace, params.targetOutput
        )

        if logger_trim.isEnabledFor(logging.DEBUG):
            logger_trim.debug(
                "Saving updated source space after no-priors characterization"
            )
            log_and_save_characterization(source_df, target_df)

        if len(source_df) < params.samplingBudget.minPoints:
            log_unable_to_proceed_with_iterative_modeling_and_raise_error(
                discoverySpace,
                target_output=params.targetOutput,
                additional_info=f"This was detected during the no-priors characterization phase: {params.samplingBudget.minPoints - len(source_df)} out of {params.samplingBudget.minPoints}.",
            )

    # maxPoints is a shared new-sample budget across no-priors and iterative phases
    numberEntities_iterative_modeling = params.samplingBudget.maxPoints - (
        len(source_df) - initial_source_space_size
    )
    if numberEntities_iterative_modeling <= 0:
        logger_trim.warning(
            "No sampling budget remains for iterative modeling; skipping it."
        )
        resources = (
            [op_output_characterization_no_prior.operation]
            if op_output_characterization_no_prior.operation is not None
            else []
        )
        return OperationOutput(
            other=[],
            resources=resources,
            metadata={},
        )

    # TRIM Iterative Modeling
    trim_module = SamplerModuleConf(
        moduleClass="TrimSampleSelector",  # this is the name of our custom sampler class -> which I guess is CustomSequentialSampleSelector
        moduleName="trim.trim_sampler",  ### If CustomSequentialSampleSelector is imported as "from trim.trim_sampler import TrimSampleSelector" then this is correct
    )
    # TrimSamplerParameters extends TrimParameters with numberEntitiesIterativeModeling
    # which tells the sampler exactly how many entities RandomWalk will draw. The sampler
    # uses this to call finalize_model() after yielding the last entity, since RandomWalk
    # stops calling anext() once the budget is met and never exhausts the generator.
    # This field must NOT live on TrimParameters itself because that model is serialised
    # TrimSamplerParameters extends TrimParameters with numberEntitiesIterativeModeling,
    # which caps the number of entities the sampler pre-orders for iterative modeling.
    # RandomWalk runs with numberEntities="all"; the sampler drives termination by either
    # exhausting list_of_entities or breaking early when the stopping criterion is met.

    # Propagate the operation ID of the noprior sampler so that TRIM can fill in
    # any rows that were skipped with default values when
    # params.missingTargetMeasurements.mode is InjectDefaultValue
    _trim_sampler_params = TrimSamplerParameters(
        **params.model_dump(),
        numberEntitiesIterativeModeling=numberEntities_iterative_modeling,
    )
    sampler_params = TrimSamplerParametersInternal(
        **_trim_sampler_params.model_dump(),
        noPriorsOperationId=(
            op_output_characterization_no_prior.operation.identifier
            if op_output_characterization_no_prior.operation is not None
            else None
        ),
    )

    trim_sampler_config = CustomSamplerConfiguration(
        module=trim_module, parameters=sampler_params
    )
    trim_rwparams = RandomWalkParameters(
        samplerConfig=trim_sampler_config,
        batchSize=1,
        # VV: The RandomWalk attempts to draw all Entities, the Sampler decides when
        # it has drawn enough samples
        numberEntities="all",
        singleMeasurement=True,
    )

    op_output_iterative_modeling = random_walk(
        discoverySpace=discoverySpace,
        operationInfo=FunctionOperationInfo.model_validate(
            {
                "metadata": {"completed operation": "Iterative Modeling Operation"},
                "actuatorConfigurationIdentifiers": (
                    operationInfo.actuatorConfigurationIdentifiers
                    if operationInfo
                    else []
                ),
            }
        ),
        parameters=trim_rwparams,
    )

    logger_trim.info(
        f"op_output_iterative_modeling.operation = {op_output_iterative_modeling.operation} "
    )

    if op_output_characterization_no_prior.operation:
        return OperationOutput(
            other=[],
            resources=[
                op_output_characterization_no_prior.operation,
                op_output_iterative_modeling.operation,
            ],
            metadata={},
        )

    return OperationOutput(
        other=[], resources=[op_output_iterative_modeling.operation], metadata={}
    )
