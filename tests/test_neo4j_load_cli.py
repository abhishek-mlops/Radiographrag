import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("load08_cli", ROOT / "scripts" / "08_load_neo4j.py")
LOAD08 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOAD08)


def test_load_requires_explicit_database_and_reset_mode():
    with pytest.raises(ValueError, match="isolated --database"):
        LOAD08.validate_load_options(None, no_reset=True, allow_reset=False)
    with pytest.raises(ValueError, match="Choose exactly one"):
        LOAD08.validate_load_options("radiology", no_reset=False, allow_reset=False)
    with pytest.raises(ValueError, match="Choose exactly one"):
        LOAD08.validate_load_options("radiology", no_reset=True, allow_reset=True)
    LOAD08.validate_load_options("radiology", no_reset=True, allow_reset=False)
    LOAD08.validate_load_options("radiology", no_reset=False, allow_reset=True)


def test_password_file_must_be_private_and_is_not_logged(tmp_path, monkeypatch):
    password_file = tmp_path / "neo4j-password"
    password_file.write_text("test-only-password\n")
    password_file.chmod(0o600)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)

    assert LOAD08.load_password("NEO4J_PASSWORD", password_file) == "test-only-password"

    password_file.chmod(0o644)
    with pytest.raises(ValueError, match="must be private"):
        LOAD08.load_password("NEO4J_PASSWORD", password_file)


def test_password_file_cannot_be_combined_with_environment(tmp_path, monkeypatch):
    password_file = tmp_path / "neo4j-password"
    password_file.write_text("test-only-password")
    password_file.chmod(0o600)
    monkeypatch.setenv("NEO4J_PASSWORD", "test-only-password")

    with pytest.raises(ValueError, match="not both"):
        LOAD08.load_password("NEO4J_PASSWORD", password_file)
