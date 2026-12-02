# Copyright IBM Corporation 2025, 2026

# SPDX-License-Identifier: MIT

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


def _make_df() -> pd.DataFrame:
    """Return a minimal DataFrame with the required classifier columns.

    Returns:
        A DataFrame with four rows containing the columns required by the classifier.
    """
    return pd.DataFrame(
        {
            "model_name": ["llama-7b"] * 4,
            "method": ["lora"] * 4,
            "number_gpus": [2, 2, 4, 4],
            "gpu_model": ["NVIDIA-A100-80GB-PCIe"] * 4,
            "tokens_per_sample": [2048] * 4,
            "batch_size": [8] * 4,
            "is_valid": [1, 0, 1, 0],
            "train_runtime": [1.0, None, 1.0, None],
        }
    )


def test_build_model_trains_and_returns_path(tmp_path: Path) -> None:
    """build_model() orchestrates download, train, clone and returns the model path.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from autoconf.model_paths import model_path
    from autoconf.utils.autoconf_build.ml_classifier import build_model

    mock_predictor = MagicMock(
        disk_usage=MagicMock(return_value=1000),
        path=str(tmp_path / "tmp_model"),
        clone_for_deployment=lambda path: Path(path).mkdir(parents=True, exist_ok=True),
    )
    mock_clone = MagicMock(
        disk_usage=MagicMock(return_value=800),
        evaluate=MagicMock(return_value={"accuracy": 0.9}),
    )

    with (
        patch(
            "autoconf.utils.autoconf_build.ml_classifier.ensure_dataset",
            return_value=tmp_path / "dataset.csv",
        ),
        patch("pandas.read_csv", return_value=_make_df()),
        patch(
            "autoconf.utils.autoconf_build.ml_classifier.fit_tabular_predictor",
            return_value=(mock_predictor, _make_df(), pd.DataFrame(), 1.0),
        ),
        patch(
            "autoconf.utils.autoconf_build.ml_classifier.TabularPredictor.load",
            return_value=mock_clone,
        ),
    ):
        assert build_model(model_root=tmp_path) == model_path(tmp_path)


def test_build_model_raises_if_model_exists(tmp_path: Path) -> None:
    """build_model() raises FileExistsError when the target model directory already exists.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from autoconf.model_paths import model_path
    from autoconf.utils.autoconf_build.ml_classifier import build_model

    model_path(tmp_path).mkdir(parents=True)
    with (
        patch(
            "autoconf.utils.autoconf_build.ml_classifier.ensure_dataset",
            return_value=tmp_path / "dataset.csv",
        ),
        patch("pandas.read_csv", return_value=_make_df()),
        pytest.raises(FileExistsError),
    ):
        build_model(model_root=tmp_path)
