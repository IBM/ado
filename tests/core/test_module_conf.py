# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for ModuleConf validators"""

import logging
import pathlib

import pytest

from ado.core.samplestore.config import SampleStoreModuleConf
from ado.modules.module import (
    ModuleConf,
    ModuleTypeEnum,
    load_module_class_or_function,
)


def test_legacy_orchestrator_prefix_is_rewritten(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """orchestrator.* prefix is rewritten to ado.* and a warning is emitted.

    Args:
        caplog: Pytest fixture capturing log records.
    """
    with caplog.at_level(logging.WARNING, logger="module"):
        conf = ModuleConf(
            moduleType=ModuleTypeEnum.SAMPLE_STORE,
            moduleName="orchestrator.core.samplestore.sql",
            moduleClass="SQLSampleStore",
        )
    assert conf.moduleName == "ado.core.samplestore.sql"
    assert "orchestrator.core.samplestore.sql" in caplog.text
    assert "ado.core.samplestore.sql" in caplog.text
    assert (
        "ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/"
        in caplog.text
    )


def test_orchestrator_not_at_prefix_is_unchanged() -> None:
    """orchestrator. mid-string is not rewritten."""
    conf = ModuleConf(
        moduleType=ModuleTypeEnum.GENERIC,
        moduleName="ado.something.orchestrator.module",
    )
    assert conf.moduleName == "ado.something.orchestrator.module"


def test_none_triggers_default_for_sample_store_type() -> None:
    """None moduleName is defaulted to ado.core.samplestore.sql for SAMPLE_STORE."""
    conf = ModuleConf(
        moduleType=ModuleTypeEnum.SAMPLE_STORE,
        moduleClass="SQLSampleStore",
    )
    assert conf.moduleName == "ado.core.samplestore.sql"


def test_samplestore_subclass_emits_rich_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SampleStoreModuleConf emits the resource-specific rich WARN callout.

    Args:
        capsys: Pytest fixture capturing stdout and stderr.
    """
    conf = SampleStoreModuleConf(
        moduleName="orchestrator.core.samplestore.sql",
        moduleClass="SQLSampleStore",
    )
    assert conf.moduleName == "ado.core.samplestore.sql"
    stderr = capsys.readouterr().err
    assert "WARN" in stderr
    assert "moduleName" in stderr
    assert "ado upgrade samplestores" in stderr
    assert (
        "ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/" in stderr
    )


@pytest.mark.parametrize("module_path", [".", "/some/non/default/path"])
def test_legacy_module_path_is_stripped(
    module_path: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A legacy modulePath is stripped from the model and a warning is logged.

    Args:
        module_path: The legacy modulePath value supplied on input.
        caplog: Pytest fixture capturing log records.
    """
    with caplog.at_level(logging.WARNING, logger="module"):
        conf = ModuleConf(
            moduleType=ModuleTypeEnum.GENERIC,
            moduleName="ado.core.samplestore.sql",
            modulePath=module_path,
        )

    assert "modulePath" not in conf.model_dump()
    assert not hasattr(conf, "modulePath")
    assert ModuleConf.model_validate(conf.model_dump()) == conf
    assert "modulePath" in caplog.text
    assert "no longer supported" in caplog.text
    assert "ado upgrade" in caplog.text


def test_unimportable_module_raises_value_error() -> None:
    """An unimportable moduleName raises ValueError."""
    conf = ModuleConf(
        moduleType=ModuleTypeEnum.GENERIC,
        moduleName="ado.this.module.does.not.exist",
        moduleClass="SomeClass",
    )

    with pytest.raises(ValueError, match="Unable to load class or function"):
        load_module_class_or_function(conf)


def test_missing_dependency_error_is_not_masked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dependency missing from an existing module raises ModuleNotFoundError.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        monkeypatch: Pytest fixture for patching sys.path.
    """
    package = tmp_path / "broken_sampler_package"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import definitely_missing_dependency_xyz\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    conf = ModuleConf(
        moduleType=ModuleTypeEnum.GENERIC,
        moduleName="broken_sampler_package",
        moduleClass="SomeClass",
    )

    with pytest.raises(ModuleNotFoundError, match="definitely_missing_dependency_xyz"):
        load_module_class_or_function(conf)
