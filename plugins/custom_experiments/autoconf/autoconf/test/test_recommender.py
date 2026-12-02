# Copyright IBM Corporation 2025, 2026

# SPDX-License-Identifier: MIT

# pyright: reportCallIssue=false

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from autoconf.utils.pydantic_models import JobConfig
from autoconf.utils.recommender import (
    get_model_prediction_and_metadata,
    recommend_min_gpu,
)

# Example configurations

valid_config_dict = {
    "model_name": "granite-3.2-8b-instruct",
    "method": "lora",
    "gpu_model": "NVIDIA-A100-80GB-PCIe",
    "tokens_per_sample": 8192.0,
    "batch_size": 16.0,
    "number_gpus": 2,
    "model_version": "2.0.0",
}

invalid_config_dict = {
    "model_name": "llama-13b",
    "method": "full",
    "gpu_model": "NVIDIA-A100-80GB-PCIe",
    "tokens_per_sample": 4096.0,
    "batch_size": 128.0,
    "number_gpus": 8,
    "model_version": "2.0.0",
}

# Convert to JobConfig instances

valid_job_config = JobConfig(**valid_config_dict)
invalid_job_config = JobConfig(**invalid_config_dict)

# Mock return values

mock_prediction_valid = [1]
mock_prediction_invalid = [0]
mock_rbc_valid = (1, [])
mock_rbc_invalid = (0, ["Invalid configuration"])


@pytest.fixture
def mock_predictor_valid() -> MagicMock:
    mock = MagicMock()

    def mock_predict(df: pd.DataFrame) -> pd.Series:
        # Simulate prediction logic based on gpus_per_worker
        print(df)
        val = 1 if int(df["number_gpus"].values[0]) == 2 else 0
        return pd.Series([val])  # Mimics .values[0] behavior

    mock.predict.side_effect = mock_predict
    return mock


@pytest.fixture
def mock_predictor_invalid() -> MagicMock:
    mock = MagicMock()

    def mock_predict(df: pd.DataFrame) -> pd.Series:
        val = -1
        return pd.Series([val])

    mock.predict.side_effect = mock_predict
    return mock


@patch(
    "autoconf.utils.rule_based_classifier.is_row_valid",
    return_value=mock_rbc_valid,
)
def test_get_model_prediction_and_metadata_valid(
    mock_is_row_valid: MagicMock, mock_predictor_valid: MagicMock
) -> None:
    print(valid_job_config)
    pred, metadata = get_model_prediction_and_metadata(
        valid_job_config, predictor=mock_predictor_valid
    )
    assert pred == 1
    assert isinstance(metadata, dict)
    assert metadata["Rule-Based Classifier error"] == ""


@patch(
    "autoconf.utils.rule_based_classifier.is_row_valid",
    return_value=mock_rbc_invalid,
)
def test_get_model_prediction_and_metadata_invalid(
    mock_is_row_valid: MagicMock, mock_predictor_valid: MagicMock
) -> None:
    pred, metadata = get_model_prediction_and_metadata(
        invalid_job_config, predictor=mock_predictor_valid
    )
    assert pred is None or pred == 0
    assert isinstance(metadata, dict)


@patch(
    "autoconf.utils.rule_based_classifier.is_row_valid",
    return_value=mock_rbc_valid,
)
def test_recommend_min_gpu_valid(
    mock_is_row_valid: MagicMock, mock_predictor_valid: MagicMock
) -> None:
    min_gpu, metadata = recommend_min_gpu(
        valid_job_config, valid_n_gpu_list=[1, 2, 4], predictor=mock_predictor_valid
    )
    assert min_gpu == 2
    assert isinstance(metadata, dict)


@patch(
    "autoconf.utils.rule_based_classifier.is_row_valid",
    return_value=mock_rbc_invalid,
)
def test_recommend_min_gpu_invalid(
    mock_is_row_valid: MagicMock, mock_predictor_invalid: MagicMock
) -> None:
    min_gpu, metadata = recommend_min_gpu(
        invalid_job_config, valid_n_gpu_list=[1, 2, 4], predictor=mock_predictor_invalid
    )
    assert min_gpu == -1
    assert isinstance(metadata, dict)


# Unit tests for min_gpu_recommender function (lines 161-187)


@pytest.fixture
def mock_load_model() -> MagicMock:
    """Mock the load_model function to return a mock predictor.

    Returns:
        A MagicMock standing in for load_model that returns a mock predictor.
    """
    mock = MagicMock()
    mock_predictor = MagicMock()

    def mock_predict(df: pd.DataFrame) -> pd.Series:
        # Simple prediction: valid if number_gpus <= 4
        val = 1 if int(df["number_gpus"].values[0]) <= 4 else 0
        return pd.Series([val])

    mock_predictor.predict.side_effect = mock_predict
    mock.return_value = mock_predictor
    return mock


def test_min_gpu_recommender_valid_model_name_mapping_granite_3_1_2b() -> None:
    """Test that invalid granite 3.1 2B model names are mapped to valid ones."""
    from autoconf.min_gpu_recommender import min_gpu_recommender
    from autoconf.utils.config_mapper import mapped_models

    # Access the original unwrapped function
    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    # Test various granite 3.1 2B variants that should be mapped
    invalid_names = [
        "granite-2b",
        "granite-2b-base",
        "granite-2b-instruct",
        "granite-3.2-2b",
    ]

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = pd.Series([1])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            for invalid_name in invalid_names:
                result = original_func(  # type: ignore[call-arg]
                    model_name=invalid_name,
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version="4.0.0",
                    gpus_per_worker=8,
                    max_gpus=8,
                )

                # Should succeed because name gets mapped
                assert result["can_recommend"] is True, (
                    f"Failed for model: {invalid_name}"
                )

                # Verify the predictor was called with mapped name
                call_args = mock_predictor.predict.call_args[0][0]
                assert (
                    call_args["model_name"].values[0] == mapped_models["GRANITE_3_1_2B"]
                )


def test_min_gpu_recommender_valid_model_name_mapping_granite_3_1_8b() -> None:
    """Test that invalid granite 3.1 8B model names are mapped to valid ones."""
    from autoconf.min_gpu_recommender import min_gpu_recommender
    from autoconf.utils.config_mapper import mapped_models

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    invalid_names = [
        "granite-8b",
        "granite-8b-instruct",
        "granite-3.2-8b-instruct",
    ]

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = pd.Series([1])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            for invalid_name in invalid_names:
                result = original_func(  # type: ignore[call-arg]
                    model_name=invalid_name,
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version="4.0.0",
                )

                assert result["can_recommend"] is True, (
                    f"Failed for model: {invalid_name}"
                )
                call_args = mock_predictor.predict.call_args[0][0]
                assert (
                    call_args["model_name"].values[0] == mapped_models["GRANITE_3_1_8B"]
                )


def test_min_gpu_recommender_valid_model_name_mapping_llama_3_1_8b() -> None:
    """Test that invalid llama 3.1 8B model names are mapped to valid ones."""
    from autoconf.min_gpu_recommender import min_gpu_recommender
    from autoconf.utils.config_mapper import mapped_models

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    invalid_names = [
        "llama-3.1-8b-instruct",
        "llama-3.1-8b-base",
    ]

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = pd.Series([1])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            for invalid_name in invalid_names:
                result = original_func(  # type: ignore[call-arg]
                    model_name=invalid_name,
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version="4.0.0",
                )

                assert result["can_recommend"] is True, (
                    f"Failed for model: {invalid_name}"
                )
                call_args = mock_predictor.predict.call_args[0][0]
                assert (
                    call_args["model_name"].values[0] == mapped_models["LLAMA_3_1_8B"]
                )


def test_min_gpu_recommender_valid_model_name_mapping_granite_4_variants() -> None:
    """Test that invalid granite 4.0 model names are mapped to valid ones."""
    from autoconf.min_gpu_recommender import min_gpu_recommender
    from autoconf.utils.config_mapper import mapped_models

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    test_cases = [
        ("granite-4.0-small", "GRANITE_4_SMALL"),
        ("granite-4.0-tiny", "GRANITE_4_TINY"),
        ("granite-4.0-micro", "GRANITE_4_MICRO"),
    ]

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = pd.Series([1])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            for invalid_name, expected_key in test_cases:
                result = original_func(  # type: ignore[call-arg]
                    model_name=invalid_name,
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version="4.0.0",
                )

                assert result["can_recommend"] is True, (
                    f"Failed for model: {invalid_name}"
                )
                call_args = mock_predictor.predict.call_args[0][0]
                assert call_args["model_name"].values[0] == mapped_models[expected_key]


def test_min_gpu_recommender_unmapped_model_name_unchanged() -> None:
    """Test that model names without mapping patterns remain unchanged."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    unmapped_names = [
        "custom-model-123",
        "gpt-4",
        "unknown-model",
    ]

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = pd.Series([1])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            for unmapped_name in unmapped_names:
                result = original_func(  # type: ignore[call-arg]
                    model_name=unmapped_name,
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version="4.0.0",
                )

                # Should still work, name just not mapped
                assert result["can_recommend"] is True, (
                    f"Failed for model: {unmapped_name}"
                )
                call_args = mock_predictor.predict.call_args[0][0]
                # Name should remain unchanged
                assert call_args["model_name"].values[0] == unmapped_name


def test_min_gpu_recommender_successful_recommendation() -> None:
    """Test successful GPU recommendation with valid inputs."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()

        def mock_predict(df: pd.DataFrame) -> pd.Series:
            # Return valid for 2 GPUs
            val = 1 if int(df["number_gpus"].values[0]) == 2 else 0
            return pd.Series([val])

        mock_predictor.predict.side_effect = mock_predict
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            result = original_func(  # type: ignore[call-arg]
                model_name="granite-3.1-8b-instruct",
                method="lora",
                gpu_model="NVIDIA-A100-80GB-PCIe",
                tokens_per_sample=2048,
                batch_size=8,
                model_version="4.0.0",
                gpus_per_worker=8,
                max_gpus=8,
            )

            assert result["can_recommend"] is True
            assert "gpus" in result
            assert "workers" in result
            assert result["gpus"] > 0
            assert result["workers"] > 0


def test_min_gpu_recommender_no_recommendation_error() -> None:
    """Test handling when no valid GPU configuration is found."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        # Always return invalid prediction
        mock_predictor.predict.return_value = pd.Series([0])
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            result = original_func(  # type: ignore[call-arg]
                model_name="granite-3.1-8b-instruct",
                method="full",
                gpu_model="NVIDIA-A100-80GB-PCIe",
                tokens_per_sample=8192,
                batch_size=128,
                model_version="4.0.0",
                gpus_per_worker=8,
                max_gpus=8,
            )

            assert result["can_recommend"] is False
            assert "gpus" not in result
            assert "workers" not in result


def test_min_gpu_recommender_validation_error() -> None:
    """Test handling of validation errors (e.g., invalid parameter values)."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()
        mock_load.return_value = mock_predictor

        # Test with invalid tokens_per_sample (negative value)
        result = original_func(  # type: ignore[call-arg]
            model_name="granite-3.1-8b-instruct",
            method="lora",
            gpu_model="NVIDIA-A100-80GB-PCIe",
            tokens_per_sample=-100,  # Invalid: negative
            batch_size=8,
            model_version="4.0.0",
        )

        assert result["can_recommend"] is False


def test_min_gpu_recommender_default_parameters() -> None:
    """Test that default parameters are used correctly."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()

        def mock_predict(df: pd.DataFrame) -> pd.Series:
            return pd.Series([1])

        mock_predictor.predict.side_effect = mock_predict
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            # Call without optional parameters
            result = original_func(  # type: ignore[call-arg]
                model_name="granite-3.1-8b-instruct",
                method="lora",
                gpu_model="NVIDIA-A100-80GB-PCIe",
                tokens_per_sample=2048,
                batch_size=8,
                model_version="4.0.0",
                # gpus_per_worker defaults to 8
                # max_gpus defaults to 8
            )

            assert result["can_recommend"] is True


def test_min_gpu_recommender_model_version_validation() -> None:
    """Test that the generated model version is handled correctly."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    valid_versions = ["4.0.0"]

    for version in valid_versions:
        with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
            mock_predictor = MagicMock()
            mock_predictor.predict.return_value = pd.Series([1])
            mock_load.return_value = mock_predictor

            with patch(
                "autoconf.utils.rule_based_classifier.is_row_valid",
                return_value=(1, []),
            ):
                result = original_func(  # type: ignore[call-arg]
                    model_name="granite-3.1-8b-instruct",
                    method="lora",
                    gpu_model="NVIDIA-A100-80GB-PCIe",
                    tokens_per_sample=2048,
                    batch_size=8,
                    model_version=version,
                )

                assert result["can_recommend"] is True
                mock_load.assert_called_once_with(model_version=version)


def test_load_model_raises_when_autogluon_not_installed(tmp_path: Path) -> None:
    """When autogluon is not importable and model is absent, FileNotFoundError is raised.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from autoconf.min_gpu_recommender import load_model

    load_model.cache_clear()
    with (
        patch.dict("sys.modules", {"autogluon.tabular": None}),
        pytest.raises(FileNotFoundError, match="autoconf_build_model"),
    ):
        load_model(model_version="4.0.0", model_root=tmp_path)


def test_load_model_trains_on_demand_when_model_absent(tmp_path: Path) -> None:
    """When autogluon is installed and model is absent, _train_autogluon_on_demand is called.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from autoconf.min_gpu_recommender import load_model

    load_model.cache_clear()
    mock_predictor = MagicMock()

    with (
        patch(
            "autoconf.min_gpu_recommender._train_autogluon_on_demand",
            side_effect=lambda root: (tmp_path / "v4-0-0").mkdir(
                parents=True, exist_ok=True
            ),
        ),
        patch(
            "autoconf.min_gpu_recommender.TabularPredictor.load",
            return_value=mock_predictor,
        ),
    ):
        assert load_model(model_version="4.0.0", model_root=tmp_path) is mock_predictor


def test_train_autogluon_on_demand_calls_build_model(tmp_path: Path) -> None:
    """_train_autogluon_on_demand calls build_model with model_root.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from autoconf.min_gpu_recommender import _train_autogluon_on_demand

    with (
        patch("autoconf.utils.autoconf_build.ml_classifier.build_model") as mock_build,
        patch("warnings.warn"),
    ):
        _train_autogluon_on_demand(tmp_path)
    mock_build.assert_called_once_with(model_root=tmp_path)


def test_min_gpu_recommender_gpu_worker_calculation() -> None:
    """Test GPU and worker calculation logic."""
    from autoconf.min_gpu_recommender import min_gpu_recommender

    original_func = getattr(min_gpu_recommender, "_original_func", min_gpu_recommender)

    with patch("autoconf.min_gpu_recommender.load_model") as mock_load:
        mock_predictor = MagicMock()

        def mock_predict(df: pd.DataFrame) -> pd.Series:
            # Return valid for 4 GPUs
            val = 1 if int(df["number_gpus"].values[0]) == 4 else 0
            return pd.Series([val])

        mock_predictor.predict.side_effect = mock_predict
        mock_load.return_value = mock_predictor

        with patch(
            "autoconf.utils.rule_based_classifier.is_row_valid", return_value=(1, [])
        ):
            result = original_func(  # type: ignore[call-arg]
                model_name="granite-3.1-8b-instruct",
                method="lora",
                gpu_model="NVIDIA-A100-80GB-PCIe",
                tokens_per_sample=2048,
                batch_size=8,
                model_version="4.0.0",
                gpus_per_worker=8,
                max_gpus=8,
            )

            assert result["can_recommend"] is True
            # With min_gpus=4 and gpus_per_worker=8:
            # workers = ceil(4/8) = 1
            # gpus = ceil(4/1) = 4
            assert result["workers"] == 1
            assert result["gpus"] == 4


# Unit tests for avoid_oom_recommender are in test_avoid_oom_recommender.py
