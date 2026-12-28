"""Cross-platform conda executable discovery tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from em_recon_agent import defaults


@pytest.fixture(autouse=True)
def _clear_conda_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONDA_PATH", raising=False)
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.setattr(defaults.shutil, "which", lambda _name: None)


def test_conda_path_environment_variable_has_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "custom-conda"
    executable.touch()
    monkeypatch.setenv("CONDA_PATH", str(executable))

    assert defaults.get_conda_path() == str(executable)


def test_conda_exe_environment_variable_is_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "conda.exe"
    executable.touch()
    monkeypatch.setenv("CONDA_EXE", str(executable))

    assert defaults.get_conda_path() == str(executable)


def test_conda_on_path_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defaults.shutil, "which", lambda _name: "/usr/bin/conda")

    assert defaults.get_conda_path() == "/usr/bin/conda"


def test_posix_miniconda_default_is_discovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "miniconda3" / "bin" / "conda"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(defaults.Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setattr(defaults.os, "name", "posix")

    assert defaults.get_conda_path() == str(executable)


def test_missing_conda_falls_back_to_command_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(defaults.Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setattr(defaults.os, "name", "posix")
    monkeypatch.setattr(defaults.Path, "is_file", lambda _self: False)

    assert defaults.get_conda_path() == "conda"
