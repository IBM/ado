# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import logging
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from ado_actuators.vllm_performance.vllm_performance_test.benchmark_models import (
    BenchmarkResult,
)
from ado_actuators.vllm_performance.vllm_performance_test.get_benchmark_results import (
    VLLMBenchmarkResultReadError,
    get_results,
)
from pydantic import HttpUrl, TypeAdapter

logger = logging.getLogger("vllm-bench")

default_geospatial_datasets_filenames = {
    "india_url_in_b64_out": "india_url_in_b64_out.jsonl",
    "valencia_url_in_b64_out": "valencia_url_in_b64_out.jsonl",
    "terramind_flood_url_in_b64_out": "terramind_flood_url_in_b64_out.jsonl",
}


class VLLMBenchmarkError(Exception):
    """Raised if there was an issue when running the benchmark"""


def resolve_custom_dataset_path(dataset: str) -> Path:
    """Resolve a built-in or custom geospatial dataset path.

    Returns:
        Path to the dataset file, either a bundled dataset or a file in the
        current working directory.

    Raises:
        ValueError: If the resolved dataset path is not an existing file.
    """

    if dataset in default_geospatial_datasets_filenames:
        dataset_filename = default_geospatial_datasets_filenames[dataset]
        parent_path = Path(__file__).parents[1]
        dataset_path = parent_path / "datasets" / dataset_filename
    else:
        # This can only happen with the geostaptial experiments using a custom dataaset file,
        # otherwise the dataset name is always one of the allowed ones.
        # Here the assumption is that the dataset file is placed in the process working directory.
        ray_working_dir = Path.cwd()
        dataset_path = ray_working_dir / dataset

    if not dataset_path.is_file():
        error_string = (
            "The dataset filename provided does not exist or "
            f"does not point to a valid file: {dataset_path}"
        )
        logger.warning(error_string)
        raise ValueError(error_string)

    logger.debug(f"Dataset path {dataset_path}")
    return dataset_path


def execute_benchmark(
    base_url: str,
    model: str,
    dataset: str,
    backend: str = "openai",
    num_prompts: int = 500,
    request_rate: int | None = None,
    max_concurrency: int | None = None,
    hf_token: str | None = None,
    benchmark_retries: int = 3,
    retries_timeout: int = 5,
    dataset_path: str | None = None,
    custom_args: dict[str, Any] | None = None,
    burstiness: float = 1,
) -> BenchmarkResult:
    """
    Execute benchmark
    :param base_url: url for vllm endpoint
    :param model: model
    :param dataset: data set name ["random"]
    :param backend: name of the vLLM benchmark backend to be used ["vllm", "openai", "openai-chat", "openai-audio", "openai-embeddings"]
    :param num_prompts: number of prompts
    :param request_rate: request rate
    :param max_concurrency: maximum number of concurrent requests
    :param hf_token: huggingface token
    :param benchmark_retries: number of benchmark execution retries
    :param retries_timeout: timeout between initial retry
    :param dataset_path: path to the dataset
    :param custom_args: custom arguments to pass to the benchmark.
    :param burstiness: burstiness factor of the request generation, 0 < burstiness < 1
    keys are vllm benchmark arguments. values are the values to pass to the arguments

    Returns:
        BenchmarkResult instance with the results of the benchmark run.

    Raises:
        VLLMBenchmarkError: If the benchmark fails to execute after
            benchmark_retries attempts, or its result cannot be read.
        ValueError: If base_url is not a valid URL format.
    """

    # Validate URL format using Pydantic
    try:
        url_adapter = TypeAdapter(HttpUrl)
        url_adapter.validate_python(base_url)
    except Exception as e:
        raise ValueError(f"Invalid URL format: {base_url}") from e

    logger.debug(
        f"executing benchmark, invoking service at {base_url} with the parameters: "
    )
    logger.debug(f"model {model}, data set {dataset}, num prompts {num_prompts}")
    logger.debug(
        f"request_rate {request_rate}, max_concurrency {max_concurrency}, benchmark retries {benchmark_retries}"
    )

    # Copy over the environment and add required variables for the benchmark
    env = dict(os.environ)
    env["VLLM_BENCH_LOGLEVEL"] = logging.getLevelName(logger.getEffectiveLevel())

    if hf_token is not None:
        env["HF_TOKEN"] = hf_token

    # Output to a random file name
    f_name = f"{uuid.uuid4().hex}.json"

    # Build the vllm bench serve command
    command = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        backend,
        "--base-url",
        base_url,
        "--dataset-name",
        dataset,
        "--model",
        model,
        "--seed",
        "12345",
        "--num-prompts",
        f"{num_prompts!s}",
        "--save-result",
        "--metric-percentiles",
        "25,50,75,99",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--result-dir",
        ".",
        "--result-filename",
        f_name,
        "--burstiness",
        f"{burstiness!s}",
    ]

    if dataset_path is not None:
        command.extend(["--dataset-path", dataset_path])
    if request_rate is not None:
        command.extend(["--request-rate", f"{request_rate!s}"])
    if max_concurrency is not None:
        command.extend(["--max-concurrency", f"{max_concurrency!s}"])
    if custom_args is not None:
        for key, value in custom_args.items():
            command.append(key)
            if value:
                command.append(f"{value!s}")

    logger.debug(f"Command line: {command}")

    timeout = retries_timeout
    for i in range(benchmark_retries):
        try:
            subprocess.check_call(command, env=env)  # noqa: S603
            break
        except subprocess.CalledProcessError as e:
            logger.warning(f"Command failed with return code {e.returncode}")
            if i < benchmark_retries - 1:
                logger.warning(
                    f"Will try again after {timeout} seconds. {benchmark_retries - 1 - i} retries remaining"
                )
                time.sleep(timeout)
                timeout *= 2
            else:
                logger.error(
                    f"Failed to execute benchmark after {benchmark_retries} attempts"
                )
                raise VLLMBenchmarkError(f"Failed to execute benchmark {e}") from e

    try:
        retval = get_results(f_name=f_name)
    except VLLMBenchmarkResultReadError:
        raise VLLMBenchmarkError from VLLMBenchmarkResultReadError

    return retval


def execute_vllm_benchmark(
    base_url: str,
    model: str,
    dataset: Literal["random", "prefix_repetition"],
    num_prompts: int = 500,
    request_rate: int | None = None,
    max_concurrency: int | None = None,
    hf_token: str | None = None,
    benchmark_retries: int = 3,
    retries_timeout: int = 5,
    burstiness: float = 1,
    number_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
    prefix_repetition_prefix_len: int = 2048,
    prefix_repetition_suffix_len: int = 128,
    prefix_repetition_num_prefixes: int = 10,
    prefix_repetition_output_len: int = 128,
    ignore_eos: bool = False,
) -> BenchmarkResult:
    """
    Execute vLLM benchmark with random or prefix repetition dataset.
    :param base_url: url for vllm endpoint
    :param model: model
    :param dataset: dataset name, one of "random" or "prefix_repetition"
    :param num_prompts: number of prompts
    :param request_rate: request rate
    :param max_concurrency: maximum number of concurrent requests
    :param hf_token: huggingface token
    :param benchmark_retries: number of benchmark execution retries
    :param retries_timeout: timeout between initial retry
    :param burstiness: burstiness factor of the request generation, 0 < burstiness < 1
    :param number_input_tokens: maximum number of input tokens for each request,
    :param max_output_tokens: maximum number of output tokens for each request,
    :param prefix_repetition_prefix_len: prefix tokens cached per request for prefix repetition dataset (default 2048),
    :param prefix_repetition_suffix_len: suffix tokens per request for prefix repetition dataset (default 128),
    :param prefix_repetition_num_prefixes: distinct cached prefixes for prefix repetition dataset (default 10),
    :param prefix_repetition_output_len: output tokens per request for prefix repetition dataset (default 128),
    :param ignore_eos: when True, pass --ignore-eos so requests generate the full
        requested number of output tokens instead of stopping at the EOS token.
        Only used when dataset='prefix_repetition'.

    Returns:
        BenchmarkResult instance with the results of the benchmark run.

    Raises:
        ValueError: If dataset is neither "random" nor "prefix_repetition".
    """

    if dataset == "random":
        custom_args: dict[str, Any] = {
            "--random-input-len": number_input_tokens,
            "--random-output-len": max_output_tokens,
        }
    elif dataset == "prefix_repetition":
        custom_args = {
            "--prefix-repetition-prefix-len": prefix_repetition_prefix_len,
            "--prefix-repetition-suffix-len": prefix_repetition_suffix_len,
            "--prefix-repetition-num-prefixes": prefix_repetition_num_prefixes,
            "--prefix-repetition-output-len": prefix_repetition_output_len,
        }
        if ignore_eos:
            # --ignore-eos takes no argument. execute_benchmark always appends the
            # key and only appends the value if it is truthy, so None emits the
            # bare flag.
            custom_args["--ignore-eos"] = None
    else:
        # We should never get here but we keep this just in case because the dataset field
        # could have another value as well that should not be used with this function.
        raise ValueError(
            f"execute_vllm_benchmark only support dataset 'random' or 'prefix_repetition', got {dataset!r}"
        )

    # Call execute_benchmark with the appropriate arguments
    return execute_benchmark(
        base_url=base_url,
        model=model,
        dataset=dataset,
        num_prompts=num_prompts,
        request_rate=request_rate,
        max_concurrency=max_concurrency,
        hf_token=hf_token,
        benchmark_retries=benchmark_retries,
        retries_timeout=retries_timeout,
        burstiness=burstiness,
        custom_args=custom_args,
    )


def execute_geospatial_benchmark(
    base_url: str,
    model: str,
    dataset: str,
    num_prompts: int = 500,
    request_rate: int | None = None,
    max_concurrency: int | None = None,
    hf_token: str | None = None,
    benchmark_retries: int = 3,
    retries_timeout: int = 5,
    burstiness: float = 1,
) -> BenchmarkResult:
    """
    Execute benchmark with geospatial dataset
    :param base_url: url for vllm endpoint
    :param model: model
    :param dataset: data set name ["random"]
    :param num_prompts: number of prompts
    :param request_rate: request rate
    :param max_concurrency: maximum number of concurrent requests
    :param hf_token: huggingface token
    :param benchmark_retries: number of benchmark execution retries
    :param retries_timeout: timeout between initial retry
    :param burstiness: burstiness factor of the request generation, 0 < burstiness < 1

    Returns:
        BenchmarkResult instance with the results of the benchmark run.
    """
    dataset_path = resolve_custom_dataset_path(dataset)

    return execute_benchmark(
        base_url=base_url,
        backend="vllm-pooling",
        model=model,
        dataset="custom",
        num_prompts=num_prompts,
        request_rate=request_rate,
        max_concurrency=max_concurrency,
        hf_token=hf_token,
        benchmark_retries=benchmark_retries,
        retries_timeout=retries_timeout,
        burstiness=burstiness,
        custom_args={
            "--dataset-path": f"{dataset_path.resolve()}",
            "--endpoint": "/pooling",
            "--skip-tokenizer-init": None,
        },
    )


def execute_tool_calling_benchmark(
    base_url: str,
    model: str,
    bfcl_categories: str,
    num_prompts: int = 500,
    request_rate: int | None = None,
    max_concurrency: int | None = None,
    hf_token: str | None = None,
    benchmark_retries: int = 3,
    retries_timeout: int = 5,
    burstiness: float = 1,
) -> BenchmarkResult:
    """
    Execute benchmark with the Berkeley Function-Calling Leaderboard (BFCL) dataset.

    Uses --backend openai-chat and --endpoint /v1/chat/completions (hardcoded).
    The dataset path is always gorilla-llm/Berkeley-Function-Calling-Leaderboard.

    :param base_url: url for vllm endpoint
    :param model: model
    :param bfcl_categories: comma-separated BFCL category names
        (e.g. "simple,live_simple,multiple")
    :param num_prompts: number of prompts
    :param request_rate: request rate
    :param max_concurrency: maximum number of concurrent requests
    :param hf_token: huggingface token
    :param benchmark_retries: number of benchmark execution retries
    :param retries_timeout: timeout between initial retry
    :param burstiness: burstiness factor of the request generation, 0 < burstiness < 1

    Returns:
        BenchmarkResult instance with the results of the benchmark run.
    """

    return execute_benchmark(
        base_url=base_url,
        backend="openai-chat",
        model=model,
        dataset="hf",
        dataset_path="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        num_prompts=num_prompts,
        request_rate=request_rate,
        max_concurrency=max_concurrency,
        hf_token=hf_token,
        benchmark_retries=benchmark_retries,
        retries_timeout=retries_timeout,
        burstiness=burstiness,
        custom_args={
            "--endpoint": "/v1/chat/completions",
            "--bfcl-categories": bfcl_categories,
        },
    )


if __name__ == "__main__":
    results = execute_geospatial_benchmark(
        base_url="http://localhost:8000",
        model="ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11",
        request_rate=2,
        max_concurrency=10,
        hf_token=os.getenv("HF_TOKEN"),
        num_prompts=100,
        dataset="india_url_in_b64_out",
    )
    print(results)
