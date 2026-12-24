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
            moduleType=ModuleTypeEnum.GENERIC,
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


def test_samplestore_module_conf_defaults_to_sql_sample_store() -> None:
    """SampleStoreModuleConf defaults to the SQLSampleStore class name."""
    conf = SampleStoreModuleConf()

    assert conf.moduleClass == "SQLSampleStore"
    assert conf.moduleType == ModuleTypeEnum.SAMPLE_STORE


def test_samplestore_module_conf_none_class_defaults_to_sql() -> None:
    """An explicit None moduleClass defaults to SQLSampleStore."""
    conf = SampleStoreModuleConf(moduleClass=None)

    assert conf.moduleClass == "SQLSampleStore"


def test_samplestore_module_conf_rejects_unregistered_class() -> None:
    """An unregistered class name raises ValueError listing available stores."""
    with pytest.raises(ValueError, match="NotASampleStore") as excinfo:
        SampleStoreModuleConf(moduleClass="NotASampleStore")

    assert "CSVSampleStore" in str(excinfo.value)
    assert "SQLSampleStore" in str(excinfo.value)


def test_samplestore_module_conf_rejects_unregistered_class_with_legacy_fields(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Legacy fields with an unregistered class are rejected.

    Args:
        capsys: Pytest fixture capturing stdout and stderr.
    """
    with pytest.raises(ValueError, match="no longer supported"):
        SampleStoreModuleConf(
            moduleClass="NotASampleStore",
            moduleName="ado.core.samplestore.sql",
            modulePath="/some/path",
        )

    stderr = capsys.readouterr().err
    assert "WARN" in stderr
    assert "rejected" in stderr


def test_samplestore_legacy_fields_are_auto_upgraded(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SampleStoreModuleConf auto-upgrades legacy fields for a registered class.

    Args:
        capsys: Pytest fixture capturing stdout and stderr.
    """
    conf = SampleStoreModuleConf(
        moduleName="orchestrator.core.samplestore.sql",
        modulePath="/some/path",
        moduleFunction=None,
        moduleClass="SQLSampleStore",
    )

    assert conf.moduleClass == "SQLSampleStore"
    assert not hasattr(conf, "moduleName")
    assert not hasattr(conf, "modulePath")
    assert not hasattr(conf, "moduleFunction")
    assert "moduleName" not in conf.model_dump()
    assert "modulePath" not in conf.model_dump()
    assert "moduleFunction" not in conf.model_dump()

    stderr = capsys.readouterr().err
    assert "WARN" in stderr
    assert "moduleName" in stderr
    assert "modulePath" in stderr
    assert "moduleFunction" in stderr
    assert "ado upgrade samplestores" in stderr
    assert (
        "ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/" in stderr
    )

    defaulted = SampleStoreModuleConf(moduleName="orchestrator.core.samplestore.sql")
    assert defaulted.moduleClass == "SQLSampleStore"
    assert "moduleName" not in defaulted.model_dump()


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


def test_missing_top_level_module_raises_value_error() -> None:
    """A missing top-level moduleName raises ValueError."""
    conf = ModuleConf(
        moduleType=ModuleTypeEnum.GENERIC,
        moduleName="nonexistent_top_level_xyz",
        moduleClass="SomeClass",
    )

    with pytest.raises(ValueError, match="Unable to load class or function"):
        load_module_class_or_function(conf)


def test_missing_class_in_existing_module_raises_value_error() -> None:
    """A missing class in an importable module raises ValueError."""
    conf = ModuleConf(
        moduleType=ModuleTypeEnum.GENERIC,
        moduleName="ado.core.samplestore.csv",
        moduleClass="NotAClass",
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
