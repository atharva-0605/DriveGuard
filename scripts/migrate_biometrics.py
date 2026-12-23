"""Safe key provisioning and idempotent AES-256-GCM biometric storage migration CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import load_settings  # noqa: E402
from backend.security.biometric_crypto import (  # noqa: E402
    BiometricKeyError,
    initialize_biometric_key_file,
    key_fingerprint,
    resolve_biometric_key,
)
from backend.vision.authentication import migrate_plaintext_biometric_profiles  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Provision external biometric encryption key and migrate legacy plaintext biometric files.",
    )
    parser.add_argument(
        "--init-key",
        action="store_true",
        help="Generate and save a new 256-bit external encryption key if missing (never overwrites existing keys).",
    )
    parser.add_argument(
        "--migrate",
        action="store_true",
        help="Atomically encrypt legacy schema_version=1 biometric JSON files after verifying round-trip decryption.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify encryption & round-trip decryption on legacy files without replacing originals.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Report key presence/fingerprint and plaintext vs encrypted file counts (never exposes key material).",
    )
    parser.add_argument("--biometric-dir", type=Path, default=None, help="Override biometric directory path.")
    parser.add_argument("--key-path", type=Path, default=None, help="Override external key file path.")
    args = parser.parse_args()

    app_settings = load_settings()
    bio_dir = (args.biometric_dir or app_settings.biometric_dir).resolve()
    key_path = (args.key_path or app_settings.biometric_encryption_key_path).resolve()

    if args.init_key:
        try:
            created = initialize_biometric_key_file(key_path)
            raw_key = resolve_biometric_key(key_path=created, biometric_dir=bio_dir, project_root=app_settings.project_root)
            print(
                json.dumps(
                    {
                        "action": "init_key",
                        "key_path": str(created),
                        "key_fingerprint": key_fingerprint(raw_key),
                    },
                    indent=2,
                )
            )
        except BiometricKeyError as exc:
            print(json.dumps({"action": "init_key", "error": str(exc)}, indent=2), file=sys.stderr)
            return 1

    if args.status or (not args.init_key and not args.migrate and not args.dry_run):
        plaintext_files: list[str] = []
        encrypted_files: list[str] = []
        other_files: list[str] = []
        if bio_dir.is_dir():
            for p in sorted(bio_dir.glob("*.json")):
                try:
                    ver = json.loads(p.read_text(encoding="utf-8")).get("schema_version")
                except Exception:
                    ver = None
                if ver == 1:
                    plaintext_files.append(p.name)
                elif ver == 2:
                    encrypted_files.append(p.name)
                else:
                    other_files.append(p.name)
        key_status = "configured"
        fp = None
        try:
            raw_key = resolve_biometric_key(
                key_path=args.key_path,
                biometric_dir=bio_dir,
                project_root=app_settings.project_root,
            )
            fp = key_fingerprint(raw_key)
        except BiometricKeyError as exc:
            key_status = f"unavailable: {exc}"
        print(
            json.dumps(
                {
                    "action": "status",
                    "biometric_dir": str(bio_dir),
                    "default_key_path": str(key_path),
                    "key_status": key_status,
                    "key_fingerprint": fp,
                    "encrypted_v2_count": len(encrypted_files),
                    "plaintext_v1_count": len(plaintext_files),
                    "other_invalid_count": len(other_files),
                },
                indent=2,
            )
        )

    if args.migrate or args.dry_run:
        try:
            report = migrate_plaintext_biometric_profiles(
                bio_dir,
                key_path=args.key_path,
                settings=app_settings,
                dry_run=bool(args.dry_run and not args.migrate),
            )
        except BiometricKeyError as exc:
            print(json.dumps({"action": "migrate", "error": str(exc)}, indent=2), file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "action": "dry_run" if (args.dry_run and not args.migrate) else "migrate",
                    "biometric_dir": report.biometric_dir,
                    "scanned_files": report.scanned_files,
                    "migrated_files": list(report.migrated_files),
                    "already_encrypted_files": list(report.already_encrypted_files),
                    "failed_files": report.failed_files,
                },
                indent=2,
            )
        )
        if report.failed_files:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
