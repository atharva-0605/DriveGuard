# DriveGuard — Biometric Storage Security & Key Management

*Companion Docs: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) · [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md) · [EVALUATION_REPORT.md](EVALUATION_REPORT.md) · [Interactive Architecture](../architecture.html)*

## 1. Biometric Storage Audit Scope

| Data Store | Stored Contents | Protection Status |
| --- | --- | --- |
| `data/biometrics/<driver_id>.json` | Normalized `128-D` SFace facial embeddings, centroid embedding, driver display name, consent flag, sample count, and timestamps (`schema_version: 2`). No raw images or videos are saved. | **Encrypted at rest with `AES-256-GCM`** |
| `data/database/safedrive.db` (`driver_profiles`) | Account ownership foreign key, `driver_identifier`, `display_name`, enrollment/calibration status flags, and `biometric_consent_at`. Zero biometric embeddings or raw images. | Local SQLite database (unencrypted relational operational metadata) |
| `data/calibration/*.json` & `data/attention_calibration/*.json` | Personalized EAR/MAR thresholds and neutral head-pose baseline offsets. | Local JSON geometric calibration thresholds (non-biometric) |

---

## 2. Cryptographic Design (`AES-256-GCM`)

Implemented in `backend/vision/authentication/crypto.py` (re-exported via `backend/security/biometric_crypto.py`) and enforced in `JsonBiometricProfileStore` (`backend/vision/authentication/storage.py`):

- **Cipher & Library**: Authenticated Encryption with Associated Data (`AEAD`) using `AES-256-GCM` via the Python `cryptography` library (`cryptography==51.0.1`).
- **Key Size & Randomness**: `256-bit` (`32-byte`) CSPRNG key (`secrets.token_bytes(32)`) and a fresh `96-bit` (`12-byte`) random nonce (`os.urandom(12)`) generated per save.
- **Additional Authenticated Data (AAD)**: Binds each ciphertext to `driveguard:biometric:v2:<driver_id>`. Tampering with ciphertext, nonce, encryption metadata, or swapping encrypted files across driver IDs fails AES-GCM authentication tag verification (`InvalidTag` -> `InvalidProfileError`).
- **Strict Decryption Policy**: Plaintext fallback is disabled during normal runtime; legacy `schema_version: 1` files are rejected until explicitly migrated. Encrypted payloads are decrypted in memory only when required for authorized biometric operations (`get_profile`, `load_all_profiles`, `save_profile`, recognition, or linking).

---

## 3. External Persistent Key Management

- **Resolution Priority** (`resolve_biometric_key()`):
  1. Explicit `BIOMETRIC_ENCRYPTION_KEY` environment variable (or `.env` override; accepts `44`-char URL-safe Base64 or `64`-char hex decoding to `32` bytes).
  2. External persistent key file at `BIOMETRIC_ENCRYPTION_KEY_PATH` (default outside the repository and database):
     - **Windows**: `%LOCALAPPDATA%\DriveGuard\keys\biometric.key`
     - **Linux / macOS**: `$XDG_CONFIG_HOME/driveguard/keys/biometric.key` or `~/.config/driveguard/keys/biometric.key`
- **Fail-Closed Guarantees**:
  - **No Hardcoded or Logged Keys**: Keys are never hardcoded, committed, returned by APIs, or written to logs (only a non-reversible 12-char SHA-256 `key_fingerprint` is shown by diagnostics).
  - **No Silent Regeneration**: Missing or corrupted keys raise `BiometricKeyError` immediately when profiles or an existing path are expected, preventing accidental data loss.
  - **No Co-Location**: Key files stored directly inside `data/biometrics/` are rejected (`BiometricKeyError`).
  - **Git Exclusions**: `.gitignore` excludes `.env`, `*.key`, `biometric*.key`, `keys/`, and `data/*`.

---

## 4. Safe Migration, Key Backup & Recovery

Use [scripts/migrate_biometrics.py](../scripts/migrate_biometrics.py) to provision keys and migrate legacy plaintext (`schema_version: 1`) records safely:

```powershell
# 1. Inspect key status and legacy vs encrypted counts (never prints secret key bytes)
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --status

# 2. Initialize a persistent external key once (refuses to overwrite existing keys)
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --init-key

# 3. Verify round-trip encryption & decryption without modifying originals
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --dry-run

# 4. Atomically migrate legacy files after verified round-trip decryption
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --migrate
```

- **Atomic Verification Guarantee**: During migration, each file is encrypted into a `.json.mig.tmp` temporary file, read back, decrypted, and checked vector-for-vector (`np.allclose`) before replacing the original file. Any validation or cryptographic failure leaves original files intact. Re-running `--migrate` is idempotent.
- **Key Backup & Recovery**:
  - Back up `%LOCALAPPDATA%\DriveGuard\keys\biometric.key` (or your `BIOMETRIC_ENCRYPTION_KEY` secret) to an encrypted password manager or offline vault immediately after `--init-key`.
  - To recover on a new host or after OS reset: restore the backed-up `biometric.key` to the default external path (or set `BIOMETRIC_ENCRYPTION_KEY` / `BIOMETRIC_ENCRYPTION_KEY_PATH`) before starting DriveGuard.
  - If an encryption key is permanently lost, existing encrypted `data/biometrics/*.json` templates cannot be decrypted by design; delete orphaned biometric records and re-enroll drivers with explicit consent.

---

## 5. Remaining Security Limitations

- **Host-Level Trust Boundary**: In a local-first deployment, encryption at rest protects biometric JSON files against casual file inspection, unencrypted backups, or repository leaks without the key file. An attacker with full administrative / OS user access on the running host can still read the user's external key file or inspect live process memory during active recognition.
- **Operational Metadata & Logs**: `data/database/safedrive.db` (sessions, incidents, analytics, account hashes/session hashes) and geometric fatigue/attention calibration files remain unencrypted locally; operating-system full-disk encryption (e.g., BitLocker / FileVault / LUKS) and NTFS/POSIX ACLs remain recommended for defense in depth.
- **Prototype Compliance Notice**: `AES-256-GCM` storage encryption improves data-at-rest hygiene, but encryption alone does not certify compliance with GDPR, BIPA, HIPAA, or automotive OEM hardware security module (HSM / TPM) requirements.
