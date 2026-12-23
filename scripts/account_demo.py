"""Lightweight CLI for SQLite initialization, account auth, driver linking, and history."""

import argparse
from getpass import getpass
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.database import DatabaseManager  # noqa: E402
from backend.security import SecurityValidationError  # noqa: E402
from backend.services import (  # noqa: E402
    AccountAuthenticationService,
    AccountServiceError,
    DriverProfileManagementService,
    DriverProfileServiceError,
    HistoricalAnalyticsService,
    MonitoringSessionService,
)
from backend.security import BiometricProofRegistry  # noqa: E402


def _prompt_login(auth: AccountAuthenticationService, email_arg: str | None = None):
    email = email_arg or input("Account email: ").strip()
    password = getpass("Password (hidden): ")
    return auth.login(email=email, password=password)


def _print_drivers(profiles) -> None:
    if not profiles:
        print("No driver profiles found for this account.")
        return
    for p in profiles:
        print(
            f"- {p.driver_identifier} ({p.display_name}) | "
            f"biometrics={p.biometric_enrollment_status} | "
            f"fatigue_calib={p.fatigue_calibration_status} | "
            f"attention_calib={p.attention_calibration_status}"
        )


def _cmd_init_db(db: DatabaseManager) -> int:
    settings.ensure_directories()
    db.initialize()
    recovered = MonitoringSessionService(
        db, proof_registry=BiometricProofRegistry(), settings=settings
    ).recover_interrupted_sessions()
    pragmas = db.get_pragmas()
    print(f"Database initialized at: {db.db_path}")
    print(
        f"SQLite PRAGMAs: foreign_keys={pragmas['foreign_keys']}, "
        f"journal_mode={pragmas['journal_mode']}, busy_timeout={pragmas['busy_timeout']}ms"
    )
    if recovered > 0:
        print(f"Recovered {recovered} stale active session(s) as INTERRUPTED.")
    return 0


def _cmd_register(db: DatabaseManager, full_name: str | None, email: str | None) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    name_val = full_name or input("Full name: ").strip()
    email_val = email or input("Email: ").strip()
    pw1 = getpass(f"Password (min {settings.auth_min_password_length} chars, hidden): ")
    pw2 = getpass("Confirm password (hidden): ")
    if pw1 != pw2:
        print("[Error] Passwords do not match.", file=sys.stderr)
        return 1
    user = auth.register(full_name=name_val, email=email_val, password=pw1)
    print(f"Registered account id={user.id} for {user.email} (active={user.is_active}).")
    return 0


def _cmd_login(db: DatabaseManager, email: str | None) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    res = _prompt_login(auth, email)
    check = auth.validate_session(res.token)
    print(
        f"Login succeeded for {check.user.email} (session_id={res.session_id}, "
        f"expires_at={res.expires_at.isoformat()})."
    )
    print("Note: Raw authentication token is intentionally never printed to terminal logs.")
    auth.logout(res.token)
    print("Ephemeral CLI login check session revoked cleanly on exit.")
    return 0


def _cmd_link_driver(
    db: DatabaseManager,
    *,
    email: str | None,
    driver_id: str,
    display_name: str | None,
) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    login_res = _prompt_login(auth, email)
    try:
        confirm = input(
            f"Authorize linking existing local biometric profile '{driver_id}' "
            f"to account '{login_res.user.email}'? [yes/no]: "
        ).strip().lower()
        authorized = confirm in ("yes", "y")
        drivers = DriverProfileManagementService(db, settings=settings)
        view = drivers.link_existing_biometric_profile(
            user_id=login_res.user.id,
            driver_identifier=driver_id,
            explicit_owner_authorization=authorized,
            display_name=display_name,
        )
        print(
            f"Linked driver '{view.driver_identifier}' ({view.display_name}) | "
            f"biometrics={view.biometric_enrollment_status}, "
            f"fatigue={view.fatigue_calibration_status}, "
            f"attention={view.attention_calibration_status}"
        )
        return 0
    finally:
        auth.logout(login_res.token)


def _cmd_create_driver(
    db: DatabaseManager,
    *,
    email: str | None,
    driver_id: str,
    display_name: str,
) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    login_res = _prompt_login(auth, email)
    try:
        drivers = DriverProfileManagementService(db, settings=settings)
        view = drivers.create_profile(
            user_id=login_res.user.id,
            driver_identifier=driver_id,
            display_name=display_name,
        )
        print(f"Created driver profile '{view.driver_identifier}' ({view.display_name}).")
        return 0
    finally:
        auth.logout(login_res.token)


def _cmd_list_drivers(db: DatabaseManager, *, email: str | None) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    login_res = _prompt_login(auth, email)
    try:
        drivers = DriverProfileManagementService(db, settings=settings)
        _print_drivers(drivers.list_profiles(user_id=login_res.user.id))
        return 0
    finally:
        auth.logout(login_res.token)


def _cmd_history(
    db: DatabaseManager, *, email: str | None, driver_id: str | None, limit: int
) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    login_res = _prompt_login(auth, email)
    try:
        analytics = HistoricalAnalyticsService(db)
        summary = analytics.get_summary_analytics(
            user_id=login_res.user.id,
            driver_identifier=driver_id,
        )
        print("=== Account Safety Analytics Summary ===")
        print(
            f"Sessions: {summary.total_sessions} | Total Duration: {summary.total_monitoring_duration_sec:.1f}s | "
            f"Avg Risk: {summary.average_valid_risk_score} | Max Risk: {summary.maximum_valid_risk_score}"
        )
        print(
            f"Coverage durations: low={summary.low_risk_duration_sec:.1f}s, "
            f"moderate={summary.moderate_risk_duration_sec:.1f}s, "
            f"high={summary.high_risk_duration_sec:.1f}s, "
            f"critical={summary.critical_risk_duration_sec:.1f}s, "
            f"partial={summary.partial_monitoring_duration_sec:.1f}s, "
            f"unavailable={summary.unavailable_monitoring_duration_sec:.1f}s"
        )
        print(f"Incidents by category: {summary.incident_counts_by_category}")
        sessions = analytics.list_sessions(
            user_id=login_res.user.id, driver_identifier=driver_id, limit=limit
        )
        for s in sessions:
            print(
                f"  - {s.id} | status={s.session_status} | dur={s.duration_seconds:.1f}s | "
                f"avg_risk={s.average_risk_score} | max_risk={s.maximum_risk_score} | "
                f"incidents={s.total_incidents} | alerts={s.total_alerts}"
            )
        return 0
    finally:
        auth.logout(login_res.token)


def _cmd_interactive(db: DatabaseManager) -> int:
    auth = AccountAuthenticationService(db, settings=settings)
    drivers = DriverProfileManagementService(db, settings=settings)
    analytics = HistoricalAnalyticsService(db)
    token: str | None = None
    active_user = None

    print("Interactive Account CLI. Commands: register, login, validate, create-driver, link-driver, list-drivers, history, logout, quit")
    try:
        while True:
            cmd = input("account> ").strip().lower()
            if cmd in ("quit", "exit", "q"):
                break
            try:
                if cmd == "register":
                    _cmd_register(db, None, None)
                elif cmd == "login":
                    if token is not None:
                        auth.logout(token)
                    res = _prompt_login(auth)
                    token = res.token
                    active_user = res.user
                    print(f"Signed in as {active_user.email} (expires {res.expires_at.isoformat()}).")
                elif cmd == "validate":
                    if token is None:
                        print("Not logged in.")
                    else:
                        v = auth.validate_session(token)
                        print(f"Valid session {v.session_id} for {v.user.email} (expires {v.expires_at.isoformat()}).")
                elif cmd == "logout":
                    if token is not None and auth.logout(token):
                        print("Session revoked.")
                    else:
                        print("No active session.")
                    token = None
                    active_user = None
                elif cmd == "list-drivers":
                    if token is None:
                        print("Please login first.")
                    else:
                        v = auth.validate_session(token)
                        _print_drivers(drivers.list_profiles(user_id=v.user.id))
                elif cmd == "create-driver":
                    if token is None:
                        print("Please login first.")
                    else:
                        v = auth.validate_session(token)
                        did = input("Driver identifier: ").strip()
                        dname = input("Display name: ").strip()
                        view = drivers.create_profile(
                            user_id=v.user.id, driver_identifier=did, display_name=dname
                        )
                        print(f"Created '{view.driver_identifier}'.")
                elif cmd == "link-driver":
                    if token is None:
                        print("Please login first.")
                    else:
                        v = auth.validate_session(token)
                        did = input("Existing driver identifier (e.g. driver_01): ").strip()
                        conf = input("Authorize linking local biometrics? [yes/no]: ").strip().lower()
                        view = drivers.link_existing_biometric_profile(
                            user_id=v.user.id,
                            driver_identifier=did,
                            explicit_owner_authorization=(conf in ("yes", "y")),
                        )
                        print(f"Linked '{view.driver_identifier}' ({view.display_name}).")
                elif cmd == "history":
                    if token is None:
                        print("Please login first.")
                    else:
                        v = auth.validate_session(token)
                        for s in analytics.list_sessions(user_id=v.user.id, limit=10):
                            print(f"  {s.id} | {s.session_status} | {s.duration_seconds:.1f}s | inc={s.total_incidents}")
                else:
                    print("Unknown command.")
            except (AccountServiceError, DriverProfileServiceError, SecurityValidationError, ValueError, PermissionError) as exc:
                print(f"[Error] {exc}")
    finally:
        if token is not None:
            auth.logout(token)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Account & DB CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize SQLite database and apply Alembic migrations.")

    p_reg = sub.add_parser("register", help="Register a new local application account.")
    p_reg.add_argument("--name", default=None, help="Full name.")
    p_reg.add_argument("--email", default=None, help="Account email.")

    p_login = sub.add_parser("login", help="Verify account login credentials securely.")
    p_login.add_argument("--email", default=None, help="Account email.")

    p_link = sub.add_parser("link-driver", help="Authorize linking an existing local biometric profile.")
    p_link.add_argument("--email", default=None, help="Account email.")
    p_link.add_argument("--driver-id", required=True, help="Existing driver identifier (e.g. driver_01).")
    p_link.add_argument("--display-name", default=None, help="Optional display name override.")

    p_create = sub.add_parser("create-driver", help="Create a new unlinked driver metadata profile.")
    p_create.add_argument("--email", default=None, help="Account email.")
    p_create.add_argument("--driver-id", required=True, help="New driver identifier.")
    p_create.add_argument("--display-name", required=True, help="Driver display name.")

    p_list = sub.add_parser("list-drivers", help="List account-owned driver profiles.")
    p_list.add_argument("--email", default=None, help="Account email.")

    p_hist = sub.add_parser("history", help="Show persisted sessions and analytics summary.")
    p_hist.add_argument("--email", default=None, help="Account email.")
    p_hist.add_argument("--driver-id", default=None, help="Optional driver filter.")
    p_hist.add_argument("--limit", type=int, default=10, help="Max sessions to display.")

    sub.add_parser("interactive", help="Run an interactive authenticated account session.")

    args = parser.parse_args()
    db = DatabaseManager(settings=settings)
    try:
        if args.command == "init-db":
            return _cmd_init_db(db)
        db.initialize()
        if args.command == "register":
            return _cmd_register(db, args.name, args.email)
        if args.command == "login":
            return _cmd_login(db, args.email)
        if args.command == "link-driver":
            return _cmd_link_driver(
                db, email=args.email, driver_id=args.driver_id, display_name=args.display_name
            )
        if args.command == "create-driver":
            return _cmd_create_driver(
                db, email=args.email, driver_id=args.driver_id, display_name=args.display_name
            )
        if args.command == "list-drivers":
            return _cmd_list_drivers(db, email=args.email)
        if args.command == "history":
            return _cmd_history(db, email=args.email, driver_id=args.driver_id, limit=args.limit)
        if args.command == "interactive":
            return _cmd_interactive(db)
        return 1
    except (
        AccountServiceError,
        DriverProfileServiceError,
        SecurityValidationError,
        ValueError,
        PermissionError,
    ) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    finally:
        db.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
