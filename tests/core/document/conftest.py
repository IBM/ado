# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib

import pytest


@pytest.fixture
def document_configuration_file() -> pathlib.Path:
    """Provide a valid document configuration fixture.

    Returns:
        Path to the document configuration YAML file.
    """
    return pathlib.Path("tests/fixtures/document.yaml")


@pytest.fixture
def document_html_configuration_file() -> pathlib.Path:
    """Provide a valid HTML document configuration fixture.

    Returns:
        Path to the HTML document configuration YAML file.
    """
    return pathlib.Path("tests/fixtures/document_html.yaml")
