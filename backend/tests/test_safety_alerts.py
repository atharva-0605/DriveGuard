"""Focused unit tests for Stage 5 Phase 5.2 intelligent safety alerts."""

import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.app.core.config import load_settings
from backend.safety.alerts import (
    AlertCategory,
    AlertConfig,
    AlertLifecycleState,
    AlertSeverity,
    AudioAlertService,
    IntelligentSafetyAlertService,
    NullAudioBackend,
    RestRecommendationState,
)
from backend.safety.risk import (
    ComponentRiskScore,
    MonitoringAvailability,
    RiskAssessment,
    RiskLevel,
    RiskTrend,
)
from backend.vision.attention.combined import CombinedDriverMonitoringService
from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.fatigue.types import DriverCalibrationProfile
from backend.vision.landmarks import LandmarkExtractionResult, LandmarkStatus


class _RecordingAudioBackend:
    """Thread-safe mock audio backend capturing played tone patterns."""

    def __init__(self, *, available: bool = True, fail_play: bool = False) -> None:
        self.available = available
        self.fail_play = fail_play
        self.played: list[tuple[tuple[int, int], ...]] = []
        self.play_gate = None

    def is_available(self) -> bool:
        return self.available

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        if self.play_gate is not None:
            self.play_gate.wait(timeout=2.0)
        if not self.available or self.fail_play:
            return False
        self.played.append(tones)
        return True


def _comp(
    name: str,
    *,
    available: bool = True,
    fresh: bool = True,
    raw_score: float | None = 5.0,
    weight: float = 0.35,
    status_label: str = "normal",
    reasons: tuple[str, ...] = (),
) -> ComponentRiskScore:
    weighted = round(raw_score * weight, 2) if (available and raw_score is not None) else None
    return ComponentRiskScore(
        name=name,
        available=available,
        fresh=fresh,
        raw_score=raw_score if available else None,
        weight=weight,
        weighted_contribution=weighted,
        status_label=status_label,
        reasons=reasons,
    )


def _assessment(
    ts: float,
    *,
    driver_id: str = "driver_test",
    session_id: str = "sess_1",
    risk_score: float | None = 5.0,
    risk_level: RiskLevel | None = RiskLevel.LOW,
    availability: MonitoringAvailability = MonitoringAvailability.AVAILABLE,
    fatigue: ComponentRiskScore | None = None,
    attention: ComponentRiskScore | None = None,
    phone: ComponentRiskScore | None = None,
    overrides: tuple[str, ...] = (),
    dominant: tuple[str, ...] = (),
    integrity: tuple[str, ...] = (),
) -> RiskAssessment:
    fat = fatigue or _comp("fatigue", weight=0.45, status_label="normal", raw_score=5.0)
    att = attention or _comp("attention", weight=0.35, status_label="attentive", raw_score=4.0)
    ph = phone or _comp("phone_activity", weight=0.20, status_label="no_phone_detected", raw_score=0.0)
    unavailable = tuple(c.name for c in (fat, att, ph) if not c.available)
    return RiskAssessment(
        driver_id=driver_id,
        session_id=session_id,
        timestamp=ts,
        risk_score=risk_score,
        is_partial_score=(availability == MonitoringAvailability.PARTIAL_MONITORING),
        risk_level=risk_level,
        availability=availability,
        fatigue_risk=fat,
        attention_risk=att,
        phone_activity_risk=ph,
        unavailable_components=unavailable,
        applied_severity_overrides=overrides,
        interaction_adjustments=(),
        interaction_bonus=0.0,
        dominant_risk_factors=dominant,
        risk_trend=RiskTrend.STABLE,
        current_level_duration_sec=0.0,
        recent_risk_events=(),
        monitoring_integrity_conditions=integrity,
        reasons=(),
        inference_ms=0.1,
        message="synthetic assessment",
    )


def test_alert_config_loads_from_settings(tmp_path) -> None:
    cfg_settings = load_settings(project_root=tmp_path)
    cfg = AlertConfig.from_settings(cfg_settings, mute_alerts=True)
    assert cfg.moderate_persistence_sec == 2.0
    assert cfg.high_persistence_sec == 1.0
    assert cfg.critical_persistence_sec == 0.0
    assert cfg.prolonged_closure_persistence_sec == 0.0
    assert cfg.moderate_cooldown_sec == 15.0
    assert cfg.high_cooldown_sec == 8.0
    assert cfg.critical_cooldown_sec == 4.0
    assert cfg.audio_muted is True


def test_low_risk_produces_no_alerts() -> None:
    service = IntelligentSafetyAlertService(mute_alerts=True, start_audio_worker=False)
    for step in range(10):
        res = service.evaluate(_assessment(10.0 + step * 0.2))
        assert res.primary_alert is None
        assert res.active_alerts == ()
        assert res.active_incidents == ()
        assert res.total_unique_alerts == 0


def test_moderate_persistence_deduplication_and_cooldown() -> None:
    service = IntelligentSafetyAlertService(mute_alerts=True, start_audio_worker=False)
    mod_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=48.0,
        status_label="elevated_fatigue",
        reasons=("Elevated PERCLOS (25%)",),
    )

    # Not yet 2.0s persistent
    assert service.evaluate(_assessment(0.0, risk_score=34.0, risk_level=RiskLevel.MODERATE, fatigue=mod_fat)).primary_alert is None
    assert service.evaluate(_assessment(1.0, risk_score=34.0, risk_level=RiskLevel.MODERATE, fatigue=mod_fat)).primary_alert is None

    # Reaches 2.0s persistence -> triggers once
    res = service.evaluate(_assessment(2.1, risk_score=35.0, risk_level=RiskLevel.MODERATE, fatigue=mod_fat))
    assert res.primary_alert is not None
    assert res.primary_alert.category == AlertCategory.ELEVATED_FATIGUE
    assert res.primary_alert.severity == AlertSeverity.WARNING
    assert res.total_unique_alerts == 1
    assert res.primary_alert.notification_count == 1
    assert "Consider taking a break" in res.primary_alert.recommendation

    # Subsequent frames within 15s cooldown deduplicate without inflating unique alerts or notifications
    res2 = service.evaluate(_assessment(5.0, risk_score=36.0, risk_level=RiskLevel.MODERATE, fatigue=mod_fat))
    assert res2.total_unique_alerts == 1
    assert res2.primary_alert is not None
    assert res2.primary_alert.notification_count == 1
    assert res2.suppressed_duplicate_count >= 1
    assert len(res2.active_incidents) == 1


def test_prolonged_eye_closure_immediate_and_bypasses_lower_cooldown() -> None:
    backend = _RecordingAudioBackend()
    service = IntelligentSafetyAlertService(audio_backend=backend, start_audio_worker=True)
    try:
        mod_att = _comp(
            "attention",
            weight=0.35,
            raw_score=42.0,
            status_label="sustained_looking_away",
            reasons=("Sustained looking away (2.5s)",),
        )
        # Trigger moderate attention alert at t=2.0s
        service.evaluate(_assessment(0.0, risk_score=35.0, risk_level=RiskLevel.MODERATE, attention=mod_att))
        res_mod = service.evaluate(_assessment(2.0, risk_score=35.0, risk_level=RiskLevel.MODERATE, attention=mod_att))
        assert res_mod.primary_alert is not None
        assert res_mod.primary_alert.category == AlertCategory.SUSTAINED_LOOKING_AWAY

        # Prolonged eye closure arrives at t=2.5s (well inside 15s moderate cooldown) -> immediate HIGH+!
        prolonged_fat = _comp(
            "fatigue",
            weight=0.45,
            raw_score=82.0,
            status_label="high_fatigue",
            reasons=("Prolonged eye closure active",),
        )
        res_high = service.evaluate(
            _assessment(
                2.5,
                risk_score=66.0,
                risk_level=RiskLevel.HIGH,
                fatigue=prolonged_fat,
                attention=mod_att,
                overrides=("Prolonged eye closure floor (HIGH)",),
            )
        )
        assert res_high.primary_alert is not None
        assert res_high.primary_alert.category == AlertCategory.PROLONGED_EYE_CLOSURE
        assert res_high.primary_alert.severity == AlertSeverity.HIGH
        assert len(res_high.active_alerts) == 2
        assert "Pull over safely" in res_high.primary_alert.recommendation

        # Give audio worker a brief moment to play the high pattern
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and service.audio_service.played_count < 1:
            time.sleep(0.01)
        assert service.audio_service.played_count >= 1
    finally:
        service.close()
    assert service.audio_service.is_running is False


def test_phone_present_alone_never_generates_phone_alert_and_stale_ignored() -> None:
    service = IntelligentSafetyAlertService(mute_alerts=True, start_audio_worker=False)
    phone_present = _comp(
        "phone_activity",
        weight=0.20,
        raw_score=0.0,
        status_label="phone_present",
        reasons=("Visible phone outside interaction region",),
    )
    # Even if overall risk happens to be MODERATE from something mild, phone_present must not emit phone alert
    for i in range(6):
        res = service.evaluate(
            _assessment(
                i * 0.5,
                risk_score=20.0,
                risk_level=RiskLevel.LOW,
                phone=phone_present,
            )
        )
        assert all(a.category != AlertCategory.SUSPECTED_PHONE_USAGE for a in res.active_alerts)

    # Stale sustained phone usage must not accumulate persistence or trigger alerts
    stale_phone = _comp(
        "phone_activity",
        weight=0.20,
        fresh=False,
        raw_score=65.0,
        status_label="sustained_suspected_usage",
        reasons=("Stale cached phone usage",),
    )
    for i in range(6):
        res = service.evaluate(
            _assessment(
                10.0 + i * 1.0,
                risk_score=40.0,
                risk_level=RiskLevel.MODERATE,
                phone=stale_phone,
            )
        )
        assert all(a.category != AlertCategory.SUSPECTED_PHONE_USAGE for a in res.active_alerts)

    # Fresh sustained phone usage triggers SUSPECTED_PHONE_USAGE cleanly after persistence
    fresh_phone = _comp(
        "phone_activity",
        weight=0.20,
        fresh=True,
        raw_score=68.0,
        status_label="sustained_suspected_usage",
        reasons=("Sustained phone near ear (3.2s)",),
    )
    service.evaluate(_assessment(20.0, risk_score=42.0, risk_level=RiskLevel.MODERATE, phone=fresh_phone))
    res_phone = service.evaluate(_assessment(22.2, risk_score=44.0, risk_level=RiskLevel.MODERATE, phone=fresh_phone))
    assert res_phone.primary_alert is not None
    assert res_phone.primary_alert.category == AlertCategory.SUSPECTED_PHONE_USAGE
    assert "Avoid using your phone" in res_phone.primary_alert.recommendation


def test_escalation_acknowledgement_and_critical_repeat() -> None:
    cfg = AlertConfig(
        high_persistence_sec=0.5,
        high_escalation_interval_sec=4.0,
        critical_cooldown_sec=2.0,
        audio_muted=True,
    )
    service = IntelligentSafetyAlertService(config=cfg, start_audio_worker=False)
    high_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=70.0,
        status_label="high_fatigue",
        reasons=("PERCLOS exceeded high fatigue threshold",),
    )

    service.evaluate(_assessment(0.0, risk_score=58.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    res1 = service.evaluate(_assessment(0.6, risk_score=58.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    assert res1.primary_alert is not None
    assert res1.primary_alert.severity == AlertSeverity.HIGH

    # Stationary acknowledgement does not clear risk or remove active alert/incident
    ack = service.acknowledge_primary_alert(timestamp=1.0)
    assert ack is not None
    assert ack.lifecycle_state == AlertLifecycleState.ACKNOWLEDGED

    # Persistent HIGH escalates after high_escalation_interval_sec (4.0s from 0.6s -> 4.7s) -> CRITICAL
    res_esc = service.evaluate(_assessment(4.7, risk_score=64.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    assert res_esc.primary_alert is not None
    assert res_esc.primary_alert.severity == AlertSeverity.CRITICAL
    assert res_esc.primary_alert.lifecycle_state == AlertLifecycleState.ESCALATED
    assert res_esc.primary_alert.escalation_count == 1
    assert res_esc.total_escalations == 1

    # Acknowledge critical alert, then ensure unresolved CRITICAL still repeats after critical_cooldown_sec
    service.acknowledge_primary_alert(timestamp=5.0)
    prev_notif = res_esc.primary_alert.notification_count
    res_rep = service.evaluate(_assessment(7.0, risk_score=76.0, risk_level=RiskLevel.CRITICAL, fatigue=high_fat))
    assert res_rep.primary_alert is not None
    assert res_rep.primary_alert.notification_count == prev_notif + 1


def test_recovery_and_tracking_loss_never_falsely_resolves_incident() -> None:
    cfg = AlertConfig(recovery_confirmation_sec=3.0, unavailable_expiry_sec=20.0, audio_muted=True)
    service = IntelligentSafetyAlertService(config=cfg, start_audio_worker=False)
    prolonged_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=80.0,
        status_label="high_fatigue",
        reasons=("Prolonged eye closure active",),
    )
    res_open = service.evaluate(
        _assessment(
            0.0,
            risk_score=65.0,
            risk_level=RiskLevel.HIGH,
            fatigue=prolonged_fat,
            overrides=("Prolonged eye closure floor (HIGH)",),
        )
    )
    assert len(res_open.active_incidents) == 1

    # Tracking loss occurs for 6 seconds -> MUST NOT falsely resolve active safety incident!
    unavail_fat = _comp("fatigue", available=False, raw_score=None, status_label="unavailable")
    unavail_att = _comp("attention", available=False, raw_score=None, status_label="driver_absent")
    unavail_ph = _comp("phone_activity", available=False, fresh=False, raw_score=None, status_label="unavailable")
    for t in (2.0, 4.0, 6.0):
        res_lost = service.evaluate(
            _assessment(
                t,
                risk_score=None,
                risk_level=None,
                availability=MonitoringAvailability.MONITORING_UNAVAILABLE,
                fatigue=unavail_fat,
                attention=unavail_att,
                phone=unavail_ph,
                integrity=("Driver face absent from camera view",),
            )
        )
        assert any(i.category == AlertCategory.PROLONGED_EYE_CLOSURE for i in res_lost.active_incidents)
        assert any(a.category == AlertCategory.DRIVER_NOT_VISIBLE for a in res_lost.active_alerts)

    # Valid normal recovery returns for >= 3.0s -> resolves alert & incident cleanly as RESOLVED
    service.evaluate(_assessment(8.0, risk_score=6.0, risk_level=RiskLevel.LOW))
    service.evaluate(_assessment(9.8, risk_score=6.0, risk_level=RiskLevel.LOW))
    res_done = service.evaluate(_assessment(11.5, risk_score=6.0, risk_level=RiskLevel.LOW))
    assert not any(a.category == AlertCategory.PROLONGED_EYE_CLOSURE for a in res_done.active_alerts)
    closed_eye = [i for i in res_done.recent_incidents if i.category == AlertCategory.PROLONGED_EYE_CLOSURE]
    assert len(closed_eye) == 1
    assert closed_eye[0].lifecycle_state == AlertLifecycleState.RESOLVED
    serialized = closed_eye[0].to_dict()
    assert serialized["category"] == "prolonged_eye_closure"
    assert serialized["lifecycle_state"] == "resolved"

    # Separate check: prolonged unavailability beyond unavailable_expiry_sec marks incident EXPIRED
    service.evaluate(
        _assessment(
            20.0,
            risk_score=65.0,
            risk_level=RiskLevel.HIGH,
            fatigue=prolonged_fat,
            overrides=("Prolonged eye closure floor (HIGH)",),
        )
    )
    res_exp = service.evaluate(
        _assessment(
            41.0,
            risk_score=None,
            risk_level=None,
            availability=MonitoringAvailability.MONITORING_UNAVAILABLE,
            fatigue=unavail_fat,
            attention=unavail_att,
            phone=unavail_ph,
            integrity=("Camera unavailable",),
        )
    )
    expired = [i for i in res_exp.recent_incidents if i.lifecycle_state == AlertLifecycleState.EXPIRED]
    assert len(expired) == 1


def test_rest_recommendation_and_self_reported_break() -> None:
    cfg = AlertConfig(
        rest_high_fatigue_persistence_sec=5.0,
        rest_prolonged_closure_count=2,
        audio_muted=True,
    )
    service = IntelligentSafetyAlertService(config=cfg, start_audio_worker=False)
    high_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=68.0,
        status_label="high_fatigue",
        reasons=("High rolling PERCLOS",),
    )
    for t in (0.0, 2.0, 4.0, 5.5):
        res = service.evaluate(_assessment(t, risk_score=58.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    assert res.rest_recommendation.active is True
    assert res.rest_recommendation.state == RestRecommendationState.RECOMMENDED
    assert "do not verify fitness to drive" in res.rest_recommendation.disclaimer

    # Self-reported break updates rest state without clearing underlying risk
    brk = service.report_break_taken(timestamp=6.0)
    assert brk.state == RestRecommendationState.REST_REPORTED
    assert brk.active is False

    # If high fatigue recurs after reported break -> REASSESSMENT_REQUIRED
    for t in (7.0, 9.0, 11.0, 12.5):
        res_re = service.evaluate(_assessment(t, risk_score=62.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    assert res_re.rest_recommendation.active is True
    assert res_re.rest_recommendation.state == RestRecommendationState.REASSESSMENT_REQUIRED


def test_audio_service_priority_queue_mute_and_unavailable_fallback() -> None:
    import threading

    gate = threading.Event()
    started = threading.Event()

    class _GatedBackend(_RecordingAudioBackend):
        def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
            started.set()
            gate.wait(timeout=2.0)
            return super().play_tone_sequence(tones)

    backend = _GatedBackend(available=True)
    audio = AudioAlertService(enabled=True, muted=False, max_queue_size=2, backend=backend, start_worker=True)

    # Occupy worker with first warning so subsequent cues deterministically queue up
    audio.enqueue(
        severity=AlertSeverity.WARNING,
        category=AlertCategory.ELEVATED_FATIGUE,
        alert_id="a0",
        timestamp=0.5,
    )
    assert started.wait(timeout=1.0)

    audio.enqueue(
        severity=AlertSeverity.WARNING,
        category=AlertCategory.SUSTAINED_LOOKING_AWAY,
        alert_id="a1",
        timestamp=1.0,
    )
    audio.enqueue(
        severity=AlertSeverity.HIGH,
        category=AlertCategory.HIGH_FATIGUE,
        alert_id="a2",
        timestamp=1.1,
    )
    # Critical cue clears obsolete lower-priority queued warnings
    ev_crit = audio.enqueue(
        severity=AlertSeverity.CRITICAL,
        category=AlertCategory.MULTIPLE_SEVERE_INDICATORS,
        alert_id="a3",
        timestamp=1.2,
    )
    assert ev_crit.queued is True
    assert audio.dropped_count >= 2

    gate.set()
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and audio.played_count < 2:
        time.sleep(0.01)
    assert audio.played_count >= 2
    audio.stop()
    assert audio.is_running is False

    # Muted & unavailable audio backends fail gracefully
    muted_audio = AudioAlertService(enabled=True, muted=True, backend=backend, start_worker=False)
    ev_muted = muted_audio.enqueue(
        severity=AlertSeverity.CRITICAL,
        category=AlertCategory.PROLONGED_EYE_CLOSURE,
        alert_id="a4",
        timestamp=2.0,
    )
    assert ev_muted.queued is False
    assert "muted" in ev_muted.reason.lower()

    null_audio = AudioAlertService(enabled=True, muted=False, backend=NullAudioBackend(), start_worker=False)
    ev_null = null_audio.enqueue(
        severity=AlertSeverity.HIGH,
        category=AlertCategory.HIGH_FATIGUE,
        alert_id="a5",
        timestamp=2.1,
    )
    assert ev_null.queued is False
    assert null_audio.available is False


def test_combined_monitoring_integration_and_cleanup(tmp_path) -> None:
    # Ensure importing safety alerts doesn't depend on winsound failing
    cfg_settings = load_settings(project_root=tmp_path)
    cfg_settings.ensure_directories()

    landmark_service = MagicMock()
    combined = CombinedDriverMonitoringService(
        landmark_service,
        driver_id="driver_test",
        settings=cfg_settings,
        enable_safety_alerts=True,
        mute_alerts=True,
    )
    combined.fatigue._store.save(
        DriverCalibrationProfile(
            driver_id="driver_test",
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
            calibrated_at="2026-01-01T00:00:00Z",
        )
    )
    combined.attention._store.save(
        AttentionCalibrationProfile(
            driver_id="driver_test",
            baseline_yaw=0.0,
            baseline_pitch=0.0,
            baseline_roll=0.0,
            yaw_std=0.02,
            pitch_std=0.02,
            roll_std=1.0,
            sample_count=40,
            valid_duration_sec=8.0,
            calibrated_at="2026-01-01T00:00:00Z",
        )
    )
    combined.reset_session("driver_test")

    missing = LandmarkExtractionResult(
        status=LandmarkStatus.NO_FACE,
        face_count=0,
        data=None,
        inference_ms=2.0,
        message="No face",
    )
    res = combined.process_landmarks(missing, timestamp=10.0)
    assert res.risk is not None
    assert res.alerts is not None
    assert res.alerts.audio_muted is True

    # Verify reset_session clears alert metrics and close() stops cleanly
    combined.reset_session("driver_test_2")
    combined.close()
    assert combined.alerts is not None
    assert combined.alerts.audio_service.is_running is False
