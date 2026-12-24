"""Targeted regression tests for simplified numeric & single-char driver identifiers."""

from dataclasses import replace
from datetime import datetime, timezone

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app.core.config import load_settings, settings as repo_settings
from backend.app.main import create_app
from backend.app.schemas.game import StartSnakeGameRequest
from backend.app.schemas.monitoring import StartMonitoringRequest
from backend.vision.attention.calibration import JsonAttentionCalibrationStore
from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.authentication.embedder import SFACE_EMBEDDING_DIM, normalize_embedding
from backend.vision.authentication.storage import JsonBiometricProfileStore, validate_driver_id
from backend.vision.authentication.types import DriverProfile as BiometricDriverProfile
from backend.vision.fatigue.calibration import JsonCalibrationStore
from backend.vision.fatigue.types import DriverCalibrationProfile


def _isolated_settings(tmp_path):
    cfg = replace(
        load_settings(project_root=tmp_path),
        yunet_model_path=repo_settings.yunet_model_path,
        sface_model_path=repo_settings.sface_model_path,
        face_landmarker_model_path=repo_settings.face_landmarker_model_path,
        yolo_model_path=repo_settings.yolo_model_path,
    )
    cfg.ensure_directories()
    return cfg


def test_validate_driver_id_accepts_numeric_and_alphanumeric_and_blocks_traversal() -> None:
    assert validate_driver_id("1") == "1"
    assert validate_driver_id(" 2 ") == "2"
    assert validate_driver_id("10") == "10"
    assert validate_driver_id("driver_01") == "driver_01"

    for bad in ("", "   ", "../1", "1/2", "driver 1", "driver.01"):
        with pytest.raises(ValueError):
            validate_driver_id(bad)


def test_downstream_schemas_and_local_stores_support_single_digit_identifiers(tmp_path) -> None:
    cfg = _isolated_settings(tmp_path)

    mon_req = StartMonitoringRequest(driver_identifier=" 1 ")
    assert mon_req.driver_identifier == "1"

    snake_req = StartSnakeGameRequest(driver_identifier="10", parked_confirmed=True)
    assert snake_req.driver_identifier == "10"

    vec = normalize_embedding(np.ones(SFACE_EMBEDDING_DIM, dtype=np.float32))
    bio_store = JsonBiometricProfileStore(cfg.biometric_dir, settings=cfg)
    saved_bio = bio_store.save_profile(
        BiometricDriverProfile(
            driver_id="1",
            display_name="A",
            embeddings=(vec,),
            centroid=vec,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
            sample_count=5,
            consent_confirmed=True,
        )
    )
    loaded_bio = bio_store.get_profile("1")
    assert saved_bio.driver_id == "1"
    assert loaded_bio.display_name == "A"

    fat_store = JsonCalibrationStore(cfg.calibration_dir)
    fat_store.save(
        DriverCalibrationProfile(
            driver_id="1",
            baseline_ear=0.30,
            baseline_mar=0.10,
            ear_std=0.01,
            mar_std=0.01,
            ear_close_threshold=0.22,
            ear_open_threshold=0.25,
            mar_yawn_threshold=0.45,
            mar_yawn_release_threshold=0.35,
            sample_count=50,
            valid_duration_sec=10.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    assert fat_store.exists("1")

    att_store = JsonAttentionCalibrationStore(cfg.attention_calibration_dir)
    att_store.save(
        AttentionCalibrationProfile(
            driver_id="1",
            baseline_yaw=0.0,
            baseline_pitch=0.0,
            baseline_roll=0.0,
            yaw_std=0.02,
            pitch_std=0.02,
            roll_std=1.0,
            sample_count=40,
            valid_duration_sec=8.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    assert att_store.exists("1")


def test_driver_creation_numeric_ids_single_char_name_and_readable_errors(tmp_path) -> None:
    cfg = _isolated_settings(tmp_path)
    app = create_app(app_settings=cfg)

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Test Owner",
                "email": "drivers_test@example.com",
                "password": "StrongPassword#2026!",
            },
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={
                "email": "drivers_test@example.com",
                "password": "StrongPassword#2026!",
            },
        )
        assert login.status_code == 200
        csrf = login.json()["csrf_token"]
        headers = {"X-CSRF-Token": csrf}

        # Numeric identifiers 1, 2, 10 + legacy driver_01 + single-character display name "A"
        cases = [("1", "A"), ("2", "B Driver"), ("10", "Driver Ten"), ("driver_01", "Legacy Driver")]
        for drv_id, name in cases:
            res = client.post(
                "/api/v1/drivers",
                headers=headers,
                json={"driver_identifier": drv_id, "display_name": name},
            )
            assert res.status_code == 201, res.text
            assert res.json()["driver_identifier"] == drv_id
            assert res.json()["display_name"] == name

        # Duplicate identifier returns 409 with readable string detail
        dup = client.post(
            "/api/v1/drivers",
            headers=headers,
            json={"driver_identifier": "1", "display_name": "Duplicate"},
        )
        assert dup.status_code == 409
        assert dup.json()["detail"] == "Driver identifier '1' is already registered."

        # Whitespace-only name / identifier rejected cleanly with 422
        blank_name = client.post(
            "/api/v1/drivers",
            headers=headers,
            json={"driver_identifier": "3", "display_name": "   "},
        )
        assert blank_name.status_code == 422
        assert isinstance(blank_name.json()["detail"], list)

        # Invalid path/space characters rejected with 422
        bad_id = client.post(
            "/api/v1/drivers",
            headers=headers,
            json={"driver_identifier": "../bad", "display_name": "Valid"},
        )
        assert bad_id.status_code == 422

        # Numeric driver "1" works seamlessly in analytics & snake game start/finish/history
        snake_start = client.post(
            "/api/v1/games/snake/start",
            headers=headers,
            json={"driver_identifier": "1", "parked_confirmed": True},
        )
        assert snake_start.status_code == 200, snake_start.text
        activity_id = snake_start.json()["id"]
        assert snake_start.json()["driver_identifier"] == "1"

        snake_finish = client.post(
            f"/api/v1/games/snake/{activity_id}/finish",
            headers=headers,
            json={"score": 10, "completion_status": "completed"},
        )
        assert snake_finish.status_code == 200

        overview = client.get("/api/v1/analytics/overview?driver_identifier=1")
        assert overview.status_code == 200
        sessions = client.get("/api/v1/analytics/sessions?driver_identifier=1")
        assert sessions.status_code == 200
