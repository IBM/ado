# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""
Pydantic models for GuideLLM benchmark output structure

This module defines the data models for parsing and validating GuideLLM
benchmark JSON output and transforming it into the standardized BenchmarkResult format.
"""

from typing import Annotated

import pydantic

from .benchmark_models import BenchmarkResult


class MetricPercentiles(pydantic.BaseModel):
    """Percentile statistics for a metric.

    Attributes:
        p25: 25th percentile value.
        p50: 50th percentile (median) value.
        p75: 75th percentile value.
        p99: 99th percentile value.
    """

    p25: Annotated[float, pydantic.Field()] = 0.0
    p50: Annotated[float, pydantic.Field()] = 0.0
    p75: Annotated[float, pydantic.Field()] = 0.0
    p99: Annotated[float, pydantic.Field()] = 0.0


class MetricCategory(pydantic.BaseModel):
    """Statistics for a metric category.

    Attributes:
        count: Number of data points.
        mean: Mean value.
        median: Median value.
        std_dev: Standard deviation of values.
        total_sum: Sum of all values.
        percentiles: Percentile distribution of values.
    """

    count: Annotated[int, pydantic.Field()] = 0
    mean: Annotated[float, pydantic.Field()] = 0.0
    median: Annotated[float, pydantic.Field()] = 0.0
    std_dev: Annotated[float, pydantic.Field()] = 0.0
    total_sum: Annotated[float, pydantic.Field()] = 0.0
    percentiles: Annotated[
        MetricPercentiles, pydantic.Field(default_factory=MetricPercentiles)
    ]


class Metric(pydantic.BaseModel):
    """A metric with successful, errored, incomplete, and total categories.

    Attributes:
        successful: Statistics for successful requests.
        errored: Statistics for errored requests.
        incomplete: Statistics for incomplete requests.
        total: Statistics across all requests.
    """

    successful: Annotated[
        MetricCategory, pydantic.Field(default_factory=MetricCategory)
    ]
    errored: Annotated[
        MetricCategory,
        pydantic.Field(
            default_factory=MetricCategory,
            validation_alias=pydantic.AliasChoices("errored", "failed"),
        ),
    ]
    incomplete: Annotated[
        MetricCategory, pydantic.Field(default_factory=MetricCategory)
    ]
    total: Annotated[MetricCategory, pydantic.Field(default_factory=MetricCategory)]


class RequestTotals(pydantic.BaseModel):
    """Request totals with successful, errored, incomplete, and total counts.

    Attributes:
        successful: Count or statistics for successful requests.
        errored: Count or statistics for errored requests.
        incomplete: Count or statistics for incomplete requests.
        total: Count or statistics across all requests.
    """

    successful: Annotated[int | MetricCategory, pydantic.Field()] = 0
    errored: Annotated[
        int | MetricCategory,
        pydantic.Field(validation_alias=pydantic.AliasChoices("errored", "failed")),
    ] = 0
    incomplete: Annotated[int | MetricCategory, pydantic.Field()] = 0
    total: Annotated[int | MetricCategory, pydantic.Field()] = 0


class BenchmarkMetrics(pydantic.BaseModel):
    """All metrics from a GuideLLM benchmark.

    Attributes:
        request_totals: Totals of requests categorized by status.
        prompt_token_count: Prompt token count statistics.
        output_token_count: Output token count statistics.
        requests_per_second: Request throughput statistics.
        output_tokens_per_second: Output token throughput statistics.
        tokens_per_second: Total token throughput statistics.
        time_to_first_token_ms: Time to first token statistics in milliseconds.
        time_per_output_token_ms: Time per output token statistics in milliseconds.
        inter_token_latency_ms: Inter-token latency statistics in milliseconds.
        request_latency: End-to-end request latency statistics.
    """

    request_totals: Annotated[
        RequestTotals, pydantic.Field(default_factory=RequestTotals)
    ]
    prompt_token_count: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    output_token_count: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    requests_per_second: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    output_tokens_per_second: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    tokens_per_second: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    time_to_first_token_ms: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    time_per_output_token_ms: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    inter_token_latency_ms: Annotated[Metric, pydantic.Field(default_factory=Metric)]
    request_latency: Annotated[Metric, pydantic.Field(default_factory=Metric)]


class Benchmark(pydantic.BaseModel):
    """A single benchmark result from GuideLLM.

    Attributes:
        duration: Benchmark duration in seconds.
        metrics: Metrics collected during the benchmark run.
    """

    duration: Annotated[float, pydantic.Field()] = 0.0
    metrics: Annotated[
        BenchmarkMetrics, pydantic.Field(default_factory=BenchmarkMetrics)
    ]


class GuideLLMOutput(pydantic.BaseModel):
    """Root structure of GuideLLM JSON output.

    Attributes:
        benchmarks: List of benchmark results.
    """

    benchmarks: Annotated[list[Benchmark], pydantic.Field(default_factory=list)]

    def to_benchmark_result(self) -> BenchmarkResult:
        """Transform GuideLLM output to standardized BenchmarkResult format.

        Returns:
            BenchmarkResult with mapped metrics.

        Raises:
            ValueError: If no benchmarks are found in the output.
        """
        if not self.benchmarks:
            raise ValueError("No benchmark results found in GuideLLM output")

        benchmark = self.benchmarks[0]
        metrics = benchmark.metrics

        # Extract request counts - handle both int and MetricCategory types
        completed = (
            metrics.request_totals.successful.count
            if isinstance(metrics.request_totals.successful, MetricCategory)
            else metrics.request_totals.successful
        )

        return BenchmarkResult(
            # Basic metrics
            duration=benchmark.duration,
            completed=completed,
            total_input_tokens=metrics.prompt_token_count.successful.total_sum,
            total_output_tokens=metrics.output_token_count.successful.total_sum,
            # Throughput metrics
            request_throughput=metrics.requests_per_second.successful.mean,
            output_throughput=metrics.output_tokens_per_second.successful.mean,
            total_token_throughput=metrics.tokens_per_second.successful.mean,
            # Time to First Token (TTFT) metrics - in milliseconds
            mean_ttft_ms=metrics.time_to_first_token_ms.successful.mean,
            median_ttft_ms=metrics.time_to_first_token_ms.successful.median,
            std_ttft_ms=metrics.time_to_first_token_ms.successful.std_dev,
            p25_ttft_ms=metrics.time_to_first_token_ms.successful.percentiles.p25,
            p50_ttft_ms=metrics.time_to_first_token_ms.successful.percentiles.p50,
            p75_ttft_ms=metrics.time_to_first_token_ms.successful.percentiles.p75,
            p99_ttft_ms=metrics.time_to_first_token_ms.successful.percentiles.p99,
            # Time Per Output Token (TPOT) metrics - in milliseconds
            mean_tpot_ms=metrics.time_per_output_token_ms.successful.mean,
            median_tpot_ms=metrics.time_per_output_token_ms.successful.median,
            std_tpot_ms=metrics.time_per_output_token_ms.successful.std_dev,
            p25_tpot_ms=metrics.time_per_output_token_ms.successful.percentiles.p25,
            p50_tpot_ms=metrics.time_per_output_token_ms.successful.percentiles.p50,
            p75_tpot_ms=metrics.time_per_output_token_ms.successful.percentiles.p75,
            p99_tpot_ms=metrics.time_per_output_token_ms.successful.percentiles.p99,
            # Inter-Token Latency (ITL) metrics - in milliseconds
            mean_itl_ms=metrics.inter_token_latency_ms.successful.mean,
            median_itl_ms=metrics.inter_token_latency_ms.successful.median,
            std_itl_ms=metrics.inter_token_latency_ms.successful.std_dev,
            p25_itl_ms=metrics.inter_token_latency_ms.successful.percentiles.p25,
            p50_itl_ms=metrics.inter_token_latency_ms.successful.percentiles.p50,
            p75_itl_ms=metrics.inter_token_latency_ms.successful.percentiles.p75,
            p99_itl_ms=metrics.inter_token_latency_ms.successful.percentiles.p99,
            # Request Latency (E2E) metrics - convert from seconds to milliseconds
            mean_e2el_ms=metrics.request_latency.successful.mean * 1000,
            median_e2el_ms=metrics.request_latency.successful.median * 1000,
            std_e2el_ms=metrics.request_latency.successful.std_dev * 1000,
            p25_e2el_ms=metrics.request_latency.successful.percentiles.p25 * 1000,
            p50_e2el_ms=metrics.request_latency.successful.percentiles.p50 * 1000,
            p75_e2el_ms=metrics.request_latency.successful.percentiles.p75 * 1000,
            p99_e2el_ms=metrics.request_latency.successful.percentiles.p99 * 1000,
        )
