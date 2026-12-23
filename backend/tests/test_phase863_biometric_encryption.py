"""Phase 8.6.3 security, key management, migration, and regression tests."""

from __future__ import annotations

import base64
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.database import DatabaseManager
from backend.security.biometric_crypto import (
    BIOMETRIC_ENCRYPTION_ALGORITHM,
    BIOMETRIC_SCHEMA_VERSION_ENCRYPTED,
    BiometricKeyError,
    decode_biometric_key,
    default_biometric_key_path,
    encode_biometric_key,
    generate_biometric_key,
    initialize_biometric_key_file,
    key_fingerprint,
)
from backend.services.account_service import AccountAuthenticationService
from backend.services.driver_profile_service import DriverProfileManagementService
from backend.vision.authentication import (
    FaceDetectionResult,
    FaceEnrollmentService,
    FaceRecognitionService,
    InvalidProfileError,
    JsonBiometricProfileStore,
    ProfileNotFoundError,
    RecognitionStatus,
    SFACE_EMBEDDING_DIM,
    SFaceEmbedder,
    YuNetFaceDetector,
    migrate_plaintext_biometric_profiles,
    normalize_embedding,
)
from backend.vision.authentication.types import DriverProfile


class _StubDetector(YuNetFaceDetector):
    def __init__(self, dets: list[FaceDetectionResult]) -> None:
        super().__init__(detector_handle=object(), min_size_px=80, min_blur_variance=10.0)
        self._dets = dets

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        return list(self._dets)


class _StubEmbedder(SFaceEmbedder):
    def __init__(self, vec: np.ndarray) -> None:
        super().__init__(recognizer_handle=object())
        self._vec = normalize_embedding(vec)

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetectionResult) -> np.ndarray:
        return self._vec


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize_embedding(rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32))


def _fake_detection() -> FaceDetectionResult:
    raw = np.zeros(15, dtype=np.float32)
    raw[0], raw[1], raw[2], raw[3], raw[14] = 80, 60, 120, 120, 0.96
    return FaceDetectionResult(
        bbox=(80, 60, 120, 120),
        landmarks=((110.0, 95.0), (160.0, 95.0), (135.0, 118.0), (118.0, 145.0), (152.0, 145.0)),
        confidence=0.96,
        raw_detection=raw,
    )


def _sharp_frame() -> np.ndarray:
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    for y in range(60, 180, 4):
        frame[y : y + 2, 80:200] = 210
    for x in range(80, 200, 6):
        frame[60:180, x : x + 2] = 60
    return frame


def test_encrypted_at_rest_format_zero_plaintext_and_auth_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY_PATH", raising=False)

    key_path = tmp_path / "external_keys" / "biometric.key"
    initialize_biometric_key_file(key_path)
    bio_dir = tmp_path / "biometrics"
    store = JsonBiometricProfileStore(bio_dir, key_path=key_path)

    vec = _unit_vec(11)
    enroll = FaceEnrollmentService(_StubDetector([_fake_detection()]), _StubEmbedder(vec), store)
    sess = enroll.create_session(
        driver_id="enc_drv_01",
        display_name="Confidential Driver",
        consent_confirmed=True,
        target_samples=3,
        min_sample_interval_sec=0.0,
    )
    frame = _sharp_frame()
    for i in range(3):
        step = sess.process_frame(frame, timestamp=float(i + 1))
        assert step.accepted is True
    assert step.completed is True

    raw_text = (bio_dir / "enc_drv_01.json").read_text(encoding="utf-8")
    envelope = json.loads(raw_text)
    assert envelope["schema_version"] == BIOMETRIC_SCHEMA_VERSION_ENCRYPTED
    assert envelope["driver_id"] == "enc_drv_01"
    assert envelope["encryption"]["algorithm"] == BIOMETRIC_ENCRYPTION_ALGORITHM
    assert "ciphertext_b64" in envelope
    assert "embeddings" not in envelope
    assert "centroid" not in envelope
    assert "Confidential Driver" not in raw_text
    assert str(round(float(vec[0]), 7)) not in raw_text

    # Non-deterministic fresh nonce on re-save
    reloaded = store.get_profile("enc_drv_01")
    store.save_profile(reloaded, overwrite=True)
    envelope2 = json.loads((bio_dir / "enc_drv_01.json").read_text(encoding="utf-8"))
    assert envelope2["encryption"]["nonce_b64"] != envelope["encryption"]["nonce_b64"]
    assert envelope2["ciphertext_b64"] != envelope["ciphertext_b64"]

    # Fresh store instance matches genuine face and rejects unknown face
    fresh_store = JsonBiometricProfileStore(bio_dir, key_path=key_path)
    recog = FaceRecognitionService(
        _StubDetector([_fake_detection()]),
        _StubEmbedder(vec),
        fresh_store,
        consistency_frames=1,
    )
    matched = recog.recognize_frame(frame)
    assert matched.status == RecognitionStatus.MATCHED
    assert matched.driver_id == "enc_drv_01"
    assert matched.display_name == "Confidential Driver"

    stranger_recog = FaceRecognitionService(
        _StubDetector([_fake_detection()]),
        _StubEmbedder(-vec),
        fresh_store,
        consistency_frames=1,
    )
    stranger = stranger_recog.recognize_frame(frame)
    assert stranger.status == RecognitionStatus.UNKNOWN

    # Deletion works cleanly
    fresh_store.delete_profile("enc_drv_01")
    assert not (bio_dir / "enc_drv_01.json").exists()
    with pytest.raises(ProfileNotFoundError):
        fresh_store.get_profile("enc_drv_01")


def test_tamper_swap_and_missing_or_invalid_key_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY_PATH", raising=False)

    key_a = generate_biometric_key()
    key_b = generate_biometric_key()
    key_path = tmp_path / "keys" / "biometric.key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(encode_biometric_key(key_a) + "\n", encoding="utf-8")

    bio_dir = tmp_path / "biometrics"
    store = JsonBiometricProfileStore(bio_dir, key_path=key_path)
    vec = _unit_vec(22)
    store.save_profile(
        DriverProfile(
            driver_id="alice_01",
            display_name="Alice",
            embeddings=(vec,),
            centroid=vec,
            created_at="2026-12-23T00:00:00+00:00",
            updated_at="2026-12-23T00:00:00+00:00",
            sample_count=1,
            consent_confirmed=True,
        )
    )

    # 1. Wrong key fails decryption (zero plaintext fallback)
    wrong_store = JsonBiometricProfileStore(bio_dir, encryption_key=key_b)
    with pytest.raises(InvalidProfileError, match="decrypt"):
        wrong_store.get_profile("alice_01")

    # 2. Tampered ciphertext fails AES-GCM authentication tag
    orig_text = (bio_dir / "alice_01.json").read_text(encoding="utf-8")
    tampered = json.loads(orig_text)
    ct = bytearray(base64.b64decode(tampered["ciphertext_b64"]))
    ct[0] ^= 0xFF
    tampered["ciphertext_b64"] = base64.b64encode(bytes(ct)).decode("ascii")
    (bio_dir / "alice_01.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(InvalidProfileError, match="authentication tag|decrypt"):
        store.get_profile("alice_01")
    profiles, errs = store.load_all_profiles()
    assert profiles == []
    assert len(errs) == 1

    # Restore valid file, then test cross-profile file swap attack (AAD binds filename/driver_id)
    (bio_dir / "alice_01.json").write_text(orig_text, encoding="utf-8")
    (bio_dir / "bob_01.json").write_text(orig_text, encoding="utf-8")
    with pytest.raises(InvalidProfileError, match="mismatch|decrypt"):
        store.get_profile("bob_01")
    (bio_dir / "bob_01.json").unlink()

    # 3. Missing key fails closed and NEVER silently regenerates a key
    key_path.unlink()
    with pytest.raises(BiometricKeyError, match="Refusing to regenerate"):
        store.get_profile("alice_01")
    assert not key_path.exists()

    # 4. Corrupt key fails closed and is never overwritten
    key_path.write_text("corrupted-not-32-bytes", encoding="utf-8")
    with pytest.raises(BiometricKeyError):
        store.get_profile("alice_01")
    assert key_path.read_text(encoding="utf-8") == "corrupted-not-32-bytes"

    # 5. Initialize refuses overwrite of existing key file
    with pytest.raises(BiometricKeyError, match="Refusing to overwrite"):
        initialize_biometric_key_file(key_path)

    # 6. Co-located key inside biometric_dir is blocked
    colocated_key = bio_dir / "biometric.key"
    colocated_key.write_text(encode_biometric_key(key_a), encoding="utf-8")
    with pytest.raises(BiometricKeyError, match="must not be stored inside"):
        JsonBiometricProfileStore(bio_dir, key_path=colocated_key).get_profile("alice_01")
    colocated_key.unlink()


def test_key_location_outside_repo_and_database_and_idempotent_safe_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("BIOMETRIC_ENCRYPTION_KEY_PATH", raising=False)

    cfg = load_settings(project_root=tmp_path)
    default_key = default_biometric_key_path()
    assert cfg.project_root not in default_key.parents
    assert cfg.database_path.parent not in default_key.parents
    assert key_fingerprint(decode_biometric_key(encode_biometric_key(generate_biometric_key())))

    bio_dir = cfg.biometric_dir
    bio_dir.mkdir(parents=True, exist_ok=True)
    vec = _unit_vec(77)

    # Write a legacy v1 plaintext profile directly
    legacy_payload = {
        "schema_version": 1,
        "driver_id": "legacy_01",
        "display_name": "Legacy Enrolled Driver",
        "consent_confirmed": True,
        "sample_count": 2,
        "embedding_dim": SFACE_EMBEDDING_DIM,
        "created_at": "2026-12-10T10:00:00+00:00",
        "updated_at": "2026-12-10T10:05:00+00:00",
        "centroid": [round(float(x), 7) for x in vec],
        "embeddings": [[round(float(x), 7) for x in vec], [round(float(x), 7) for x in vec]],
    }
    legacy_path = bio_dir / "legacy_01.json"
    legacy_text = json.dumps(legacy_payload, indent=2) + "\n"
    legacy_path.write_text(legacy_text, encoding="utf-8")

    # Runtime refuses plaintext fallback prior to migration
    key_path = tmp_path / "ext_keys" / "biometric.key"
    initialize_biometric_key_file(key_path)
    store = JsonBiometricProfileStore(bio_dir, key_path=key_path)
    with pytest.raises(InvalidProfileError, match="Unencrypted legacy"):
        store.get_profile("legacy_01")

    # Corrupt / mismatch legacy file fails migration safely while leaving valid legacy untouched
    bad_path = bio_dir / "bad_legacy.json"
    bad_orig = '{"schema_version": 1, "driver_id": "wrong_id", "display_name": "X", "consent_confirmed": true, "embeddings": [[1.0]]}'
    bad_path.write_text(bad_orig, encoding="utf-8")

    # Dry run does not mutate original plaintext
    dry = migrate_plaintext_biometric_profiles(bio_dir, key_path=key_path, dry_run=True)
    assert "legacy_01.json" in dry.migrated_files
    assert "bad_legacy.json" in dry.failed_files
    assert legacy_path.read_text(encoding="utf-8") == legacy_text
    assert bad_path.read_text(encoding="utf-8") == bad_orig

    # Actual migration encrypts legacy_01 atomically & preserves bad_legacy untouched
    rep = migrate_plaintext_biometric_profiles(bio_dir, key_path=key_path, dry_run=False)
    assert rep.migrated_files == ("legacy_01.json",)
    assert "bad_legacy.json" in rep.failed_files
    assert bad_path.read_text(encoding="utf-8") == bad_orig
    assert not list(bio_dir.glob("*.tmp"))
    bad_path.unlink()

    # Second migration run is idempotent
    rep2 = migrate_plaintext_biometric_profiles(bio_dir, key_path=key_path, dry_run=False)
    assert rep2.migrated_files == ()
    assert rep2.already_encrypted_files == ("legacy_01.json",)

    # Verify DriverProfileManagementService DB linking & deletion work seamlessly with encrypted store
    loaded = store.get_profile("legacy_01")
    assert loaded.display_name == "Legacy Enrolled Driver"
    assert loaded.consent_confirmed is True
    assert np.allclose(loaded.centroid, vec, atol=1e-6)

    db = DatabaseManager(db_path=cfg.database_path, busy_timeout_ms=5000, wal_mode=True)
    db.initialize()
    acct_svc = AccountAuthenticationService(db, settings=cfg)
    user = acct_svc.register(
        email="sec_test@driveguard.local",
        full_name="Security Tester",
        password="StrongPassword!1234",
    )
    drv_svc = DriverProfileManagementService(db, settings=replace(cfg, biometric_encryption_key_path=key_path), biometric_store=store)
    linked = drv_svc.link_existing_biometric_profile(
        user_id=user.id,
        driver_identifier="legacy_01",
        explicit_owner_authorization=True,
    )
    assert linked.biometric_enrollment_status == "enrolled"
    assert linked.biometric_consent_at is not None
    del_rep = drv_svc.delete_profile(
        user_id=user.id,
        driver_identifier="legacy_01",
        confirm=True,
        delete_local_files=True,
    )
    assert del_rep.database_deleted is True
    assert not legacy_path.exists()
    db.dispose()
