"""Smoke tests for centralized application configuration."""

from pathlib import Path

import pytest

from backend.app.core.config import Settings, load_settings

_CONFIG_ENV_VARS = (
    "APP_NAME",
    "APP_ENV",
    "LOG_LEVEL",
    "MODEL_DIR",
    "DATA_DIR",
    "CAMERA_INDEX",
    "FRAME_WIDTH",
    "FRAME_HEIGHT",
    "TARGET_PREVIEW_FPS",
)


def _clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _CONFIG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_default_settings_and_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_config_env(monkeypatch)
    fake_root = tmp_path / "workspace"
    fake_root.mkdir()

    loaded = load_settings(env_file=fake_root / ".env", project_root=fake_root)

    assert isinstance(loaded, Settings)
    assert loaded.app_name == "SafeDrive Cockpit 2.0"
    assert loaded.app_env == "development"
    assert loaded.log_level == "INFO"
    assert loaded.project_root == fake_root.resolve()
    assert loaded.backend_dir == (fake_root / "backend").resolve()
    assert loaded.model_dir == (fake_root / "backend" / "models").resolve()
    assert loaded.data_dir == (fake_root / "data").resolve()
    assert loaded.camera_index == 0
    assert loaded.frame_width == 640
    assert loaded.frame_height == 480
    assert loaded.target_preview_fps == 20


def test_load_settings_from_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_config_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=SafeDrive Test",
                "APP_ENV=testing",
                "LOG_LEVEL=debug",
                "MODEL_DIR=custom_models",
                "DATA_DIR=custom_data",
                "CAMERA_INDEX=1",
                "FRAME_WIDTH=1280",
                "FRAME_HEIGHT=720",
                "TARGET_PREVIEW_FPS=15",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_settings(env_file=env_file, project_root=tmp_path)

    assert loaded.app_name == "SafeDrive Test"
    assert loaded.app_env == "testing"
    assert loaded.log_level == "DEBUG"
    assert loaded.model_dir == (tmp_path / "custom_models").resolve()
    assert loaded.data_dir == (tmp_path / "custom_data").resolve()
    assert loaded.camera_index == 1
    assert loaded.frame_width == 1280
    assert loaded.frame_height == 720
    assert loaded.target_preview_fps == 15


def test_env_var_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_config_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("CAMERA_INDEX=2\nTARGET_PREVIEW_FPS=10\n", encoding="utf-8")
    monkeypatch.setenv("CAMERA_INDEX", "3")

    loaded = load_settings(env_file=env_file, project_root=tmp_path)

    assert loaded.camera_index == 3
    assert loaded.target_preview_fps == 10


def test_invalid_numeric_config_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("CAMERA_INDEX", "-1")

    with pytest.raises(ValueError, match="CAMERA_INDEX"):
        load_settings(env_file=tmp_path / ".env", project_root=tmp_path)

    monkeypatch.setenv("CAMERA_INDEX", "0")
    monkeypatch.setenv("FRAME_WIDTH", "not-an-int")

    with pytest.raises(ValueError, match="FRAME_WIDTH"):
        load_settings(env_file=tmp_path / ".env", project_root=tmp_path)
