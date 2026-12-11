# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Pydantic model for the parameters that define a vLLM deployment."""

import logging
from enum import Enum
from typing import Annotated, Any

import pydantic
from ado_actuators.vllm_performance.k8s import VLLMVersionExtractionError
from ado_actuators.vllm_performance.version_utils import VLLMVersionChecker

from ado.utilities.pydantic import Defaultable, NonEmptyStr

logger = logging.getLogger(__name__)


class VLLMDtype(Enum):
    """Data types supported by vLLM.

    Attributes:
        AUTO: Automatically select data type.
        HALF: Half precision float (FP16).
        FLOAT16: 16-bit floating point.
        BFLOAT16: Brain floating point 16.
        FLOAT: Standard single-precision float.
        FLOAT32: 32-bit floating point.
    """

    AUTO = "auto"
    HALF = "half"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT = "float"
    FLOAT32 = "float32"


def _image_discriminator(value: Any) -> str | None:  # noqa: ANN401
    """Select the member of the image union that a value belongs to.

    Args:
        value: The raw value of the image parameter.

    Returns:
        The tag of the union member matching the type of the value, or None if
        the value is neither a string nor a list or tuple.
    """
    if isinstance(value, str):
        return "image"
    if isinstance(value, list | tuple):
        return "image_version_pair"
    return None


class VLLMDeploymentParameters(pydantic.BaseModel):
    """Parameters defining a vLLM deployment, parsed from entity property values."""  # noqa: DOC601, DOC603

    model: Annotated[str, pydantic.Field(description="The LLM model to serve")]
    image: Annotated[
        Annotated[NonEmptyStr, pydantic.Tag("image")]
        | Annotated[
            tuple[NonEmptyStr, NonEmptyStr], pydantic.Tag("image_version_pair")
        ],
        pydantic.Discriminator(
            _image_discriminator,
            custom_error_type="invalid_image",
            custom_error_message=(
                "image must be a string or an [image, vLLM version] pair"
            ),
        ),
        pydantic.Field(
            description="The vLLM container image, or an [image, vLLM version] pair"
        ),
    ]
    n_gpus: Annotated[int, pydantic.Field(description="Number of GPUs")] = 1
    gpu_type: Annotated[str, pydantic.Field(description="Type of the GPU to use")] = (
        "NVIDIA-A100-80GB-PCIe"
    )
    n_cpus: Annotated[int, pydantic.Field(description="Number of CPUs")] = 8
    memory: Annotated[str, pydantic.Field(description="Pod memory")] = "128Gi"
    max_batch_tokens: Annotated[
        int,
        pydantic.Field(description="Maximum number of batched tokens per iteration"),
    ] = 16384
    gpu_memory_utilization: Annotated[
        float, pydantic.Field(description="Fraction of GPU memory vLLM may use")
    ] = 0.9
    dtype: Annotated[
        VLLMDtype,
        pydantic.Field(description="Data type for model weights and activations"),
    ] = VLLMDtype.AUTO
    cpu_offload: Annotated[
        int, pydantic.Field(description="Space in GiB to offload to CPU, per GPU")
    ] = 0
    max_num_seq: Annotated[
        int, pydantic.Field(description="Maximum number of sequences per iteration")
    ] = 256
    renderer_num_workers: Annotated[
        Defaultable[int],
        pydantic.Field(
            ge=0,
            description="Number of renderer workers. A positive value enables the threadpool",
        ),
    ] = 0
    reasoning_parser: Annotated[
        str | None, pydantic.Field(description="vLLM reasoning parser (e.g. qwen3)")
    ] = None
    tool_call_parser: Annotated[
        str | None,
        pydantic.Field(description="vLLM tool call parser (e.g. qwen3_coder)"),
    ] = None
    io_processor_plugin: Annotated[
        str | None, pydantic.Field(description="vLLM IO processor plugin")
    ] = None
    kv_cache_dtype: Annotated[
        str | None,
        pydantic.Field(
            description="KV cache data type (e.g. fp8). If unset, the vLLM default is used"
        ),
    ] = None
    max_model_len: Annotated[
        int | None,
        pydantic.Field(
            description="Maximum number of tokens the model can process at once"
        ),
    ] = None
    language_model_only: Annotated[
        bool, pydantic.Field(description="Run vLLM in language-model-only mode")
    ] = False
    enable_auto_tool_choice: Annotated[
        bool, pydantic.Field(description="Enable automatic tool choice in vLLM")
    ] = False
    enable_prefix_caching: Annotated[
        bool, pydantic.Field(description="Enable prefix caching in vLLM")
    ] = False
    skip_tokenizer_init: Annotated[
        bool, pydantic.Field(description="Skip tokenizer initialization in vLLM")
    ] = False
    enforce_eager: Annotated[
        bool, pydantic.Field(description="Enforce PyTorch eager mode in vLLM")
    ] = False

    @property
    def image_name(self) -> str:
        """The container image name.

        Returns:
            The image, or the first element of an [image, vLLM version] pair.
        """
        if isinstance(self.image, tuple):
            return self.image[0]
        return self.image

    @property
    def threadpool_requested(self) -> bool:
        """Whether the deployment requests a renderer threadpool.

        Returns:
            True if renderer_num_workers is positive, False otherwise.
        """
        return self.renderer_num_workers > 0

    def supports_threadpool(self) -> bool:
        """Check whether the vLLM version of the image supports a threadpool.

        The vLLM version is the second element of an [image, vLLM version] pair,
        or is extracted from the image tag. If extraction fails, the error is
        logged and the whole image string is checked as a version.

        Returns:
            True if the vLLM version supports a threadpool, or if the version
            cannot be parsed. False otherwise.
        """
        if isinstance(self.image, tuple):
            return VLLMVersionChecker.supports_threadpool(self.image[1])

        try:
            vllm_version = VLLMVersionChecker.extract_version_from_image(self.image)
        except VLLMVersionExtractionError as error:
            logger.error(f"Failed to extract version from image: {error}")
            vllm_version = self.image
        return VLLMVersionChecker.supports_threadpool(vllm_version)
