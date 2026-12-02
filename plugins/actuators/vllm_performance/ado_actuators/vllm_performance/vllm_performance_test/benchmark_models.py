# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""
Pydantic models for benchmarks

This module defines shared data models for benchmark results and parameters that can be used
by both vLLM and GuideLLM benchmarks, ensuring consistent output format.
"""

from typing import TYPE_CHECKING, Annotated

import pydantic
from pydantic import AfterValidator

if TYPE_CHECKING:
    from ado.schema.experiment import Experiment, ParameterizedExperiment
    from ado.schema.observed_property import ObservedPropertyValue


def none_if_negative(value: int | None) -> int | None:
    return value if value is not None and value > 0 else None


class BenchmarkParameters(pydantic.BaseModel):
    """Model for common benchmark parameters extracted from experiment values.

    Attributes:
        model: Target LLM model name.
        endpoint: API endpoint URL for the model service.
        request_rate: Request rate in requests per second.
        max_concurrency: Maximum number of concurrent requests.
        num_prompts: Number of prompts to send.
        number_input_tokens: Number of input tokens per prompt.
        max_output_tokens: Maximum number of output tokens to generate.
        prefix_repetition_prefix_len: Length of the shared prefix in tokens.
        prefix_repetition_suffix_len: Length of the unique suffix in tokens.
        prefix_repetition_num_prefixes: Number of unique prefixes.
        prefix_repetition_output_len: Number of output tokens for prefix repetition.
        ignore_eos: Whether to ignore the end-of-sequence token during generation.
        burstiness: Burstiness factor for request arrival process.
        dataset: Dataset name or type to use for benchmarking.
        bfcl_categories: Berkeley Function Calling Leaderboard categories to evaluate.
    """

    model: Annotated[str, pydantic.Field()]
    endpoint: Annotated[str | None, pydantic.Field()] = None
    request_rate: Annotated[
        int | None, pydantic.Field(), AfterValidator(none_if_negative)
    ] = None
    max_concurrency: Annotated[
        int | None, pydantic.Field(), AfterValidator(none_if_negative)
    ] = None
    num_prompts: Annotated[int, pydantic.Field(gt=0)] = 500
    number_input_tokens: Annotated[int | None, pydantic.Field()] = None
    max_output_tokens: Annotated[int | None, pydantic.Field()] = None
    prefix_repetition_prefix_len: Annotated[int, pydantic.Field(gt=0)] = 2048
    prefix_repetition_suffix_len: Annotated[int, pydantic.Field(gt=0)] = 128
    prefix_repetition_num_prefixes: Annotated[int, pydantic.Field(gt=0)] = 10
    prefix_repetition_output_len: Annotated[int, pydantic.Field(gt=0)] = 128
    ignore_eos: Annotated[bool, pydantic.Field()] = False
    burstiness: Annotated[float, pydantic.Field()] = 1.0
    dataset: Annotated[str | None, pydantic.Field()] = "random"
    bfcl_categories: Annotated[str, pydantic.Field()] = "simple,live_simple,multiple"


class BenchmarkResult(pydantic.BaseModel):
    """Standardized benchmark results format.

    This model represents the output format used by both vLLM and GuideLLM benchmarks,
    ensuring consistency across different benchmark tools.

    Attributes:
        duration: Total duration of the benchmark run in seconds.
        completed: Total number of completed requests.
        total_input_tokens: Total number of input tokens processed.
        total_output_tokens: Total number of output tokens generated.
        request_throughput: Request throughput in requests per second.
        output_throughput: Output token throughput in tokens per second.
        total_token_throughput: Total token throughput in tokens per second.
        mean_ttft_ms: Mean time to first token in milliseconds.
        median_ttft_ms: Median time to first token in milliseconds.
        std_ttft_ms: Standard deviation of time to first token in milliseconds.
        p25_ttft_ms: 25th percentile of time to first token in milliseconds.
        p50_ttft_ms: 50th percentile of time to first token in milliseconds.
        p75_ttft_ms: 75th percentile of time to first token in milliseconds.
        p99_ttft_ms: 99th percentile of time to first token in milliseconds.
        mean_tpot_ms: Mean time per output token in milliseconds.
        median_tpot_ms: Median time per output token in milliseconds.
        std_tpot_ms: Standard deviation of time per output token in milliseconds.
        p25_tpot_ms: 25th percentile of time per output token in milliseconds.
        p50_tpot_ms: 50th percentile of time per output token in milliseconds.
        p75_tpot_ms: 75th percentile of time per output token in milliseconds.
        p99_tpot_ms: 99th percentile of time per output token in milliseconds.
        mean_itl_ms: Mean inter-token latency in milliseconds.
        median_itl_ms: Median inter-token latency in milliseconds.
        std_itl_ms: Standard deviation of inter-token latency in milliseconds.
        p25_itl_ms: 25th percentile of inter-token latency in milliseconds.
        p50_itl_ms: 50th percentile of inter-token latency in milliseconds.
        p75_itl_ms: 75th percentile of inter-token latency in milliseconds.
        p99_itl_ms: 99th percentile of inter-token latency in milliseconds.
        mean_e2el_ms: Mean end-to-end request latency in milliseconds.
        median_e2el_ms: Median end-to-end request latency in milliseconds.
        std_e2el_ms: Standard deviation of end-to-end request latency in milliseconds.
        p25_e2el_ms: 25th percentile of end-to-end request latency in milliseconds.
        p50_e2el_ms: 50th percentile of end-to-end request latency in milliseconds.
        p75_e2el_ms: 75th percentile of end-to-end request latency in milliseconds.
        p99_e2el_ms: 99th percentile of end-to-end request latency in milliseconds.
    """

    # Basic metrics
    duration: Annotated[float, pydantic.Field()] = 0.0
    completed: Annotated[int, pydantic.Field()] = 0
    total_input_tokens: Annotated[float, pydantic.Field()] = 0.0
    total_output_tokens: Annotated[float, pydantic.Field()] = 0.0

    # Throughput metrics
    request_throughput: Annotated[float, pydantic.Field()] = 0.0
    output_throughput: Annotated[float, pydantic.Field()] = 0.0
    total_token_throughput: Annotated[float, pydantic.Field()] = 0.0

    # Time to First Token (TTFT) metrics - in milliseconds
    mean_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    median_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    std_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    p25_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    p50_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    p75_ttft_ms: Annotated[float, pydantic.Field()] = 0.0
    p99_ttft_ms: Annotated[float, pydantic.Field()] = 0.0

    # Time Per Output Token (TPOT) metrics - in milliseconds
    mean_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    median_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    std_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    p25_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    p50_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    p75_tpot_ms: Annotated[float, pydantic.Field()] = 0.0
    p99_tpot_ms: Annotated[float, pydantic.Field()] = 0.0

    # Inter-Token Latency (ITL) metrics - in milliseconds
    mean_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    median_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    std_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    p25_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    p50_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    p75_itl_ms: Annotated[float, pydantic.Field()] = 0.0
    p99_itl_ms: Annotated[float, pydantic.Field()] = 0.0

    # Request Latency (E2E) metrics - in milliseconds
    mean_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    median_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    std_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    p25_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    p50_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    p75_e2el_ms: Annotated[float, pydantic.Field()] = 0.0
    p99_e2el_ms: Annotated[float, pydantic.Field()] = 0.0

    def to_observed_property_values(
        self, experiment: "Experiment | ParameterizedExperiment"
    ) -> list["ObservedPropertyValue"]:
        """Convert BenchmarkResult to a list of ObservedPropertyValue instances.

        This method extracts the results for the experiment and returns them as PropertyValues.
        Only properties in the result that are listed by the experiment are returned.

        Args:
            experiment: Experiment definition with observed properties.

        Returns:
            A list of ObservedPropertyValue instances.
        """
        from ado.schema.observed_property import ObservedPropertyValue
        from ado.schema.property_value import ValueTypeEnum

        measured_values = []
        results_dict = self.model_dump()

        # Get observed properties
        observed = experiment.observedProperties
        for op in observed:
            # for every observed property
            target = op.targetProperty.identifier
            # get measured value
            value = results_dict.get(target)
            if value is None:
                # default non-measured property
                value = -1
            # Set the type
            if isinstance(value, str):
                value_type = ValueTypeEnum.STRING_VALUE_TYPE
            elif isinstance(value, bytes):
                value_type = ValueTypeEnum.BLOB_VALUE_TYPE
            elif isinstance(value, list):
                value_type = ValueTypeEnum.VECTOR_VALUE_TYPE
            else:
                value_type = ValueTypeEnum.NUMERIC_VALUE_TYPE
            # build property value
            property_value = ObservedPropertyValue(
                value=value,
                property=op,
                valueType=value_type,
            )
            measured_values.append(property_value)
        return measured_values
