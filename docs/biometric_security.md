# DriveGuard — Biometric Storage Security & Key Management

*Related: [Evaluation & Validation](evaluation.md) · [Interactive Architecture](../showcase/architecture.html)*

## 1. Storage Scope

| Data Store | Stored Contents | Protection |
| --- | --- | --- |
| `data/biometrics/<driver_id>.json` | Normalized `128-D` SFace facial embeddings, centroid embedding, display name, consent flag, sample count, and timestamps (`schema_version: 2`). No raw images or videos are saved. | **Encrypted at rest (`AES-256-GCM`)** |
| `data/database/safedrive.db` (`driver_profiles`) | Account FK, `driver_identifier`, `display_name`, enrollment/calibration flags, `biometric_consent_at`. Zero embeddings or raw images. | Local SQLite (unencrypted operational metadata) |
| `data/calibration/*.json` & `data/attention_calibration/*.json` | Personalized EAR/MAR thresholds and neutral head-pose baseline offsets. | Local JSON (non-biometric) |

---

## 2. Cryptographic Design (`AES-256-GCM`)

Implemented in `backend/vision/authentication/crypto.py` (re-exported via `backend/security/biometric_crypto.py`) and enforced by `JsonBiometricProfileStore` (`backend/vision/authentication/storage.py`):

- **Cipher:** `AES-256-GCM` (AEAD) via `cryptography==51.0.1`.
- **Key & Nonce:** `256-bit` (`32-byte`) CSPRNG key (`secrets.token_bytes(32)`) and fresh `96-bit` (`12-byte`) random nonce (`os.urandom(12)`) per write.
- **AAD Binding:** Binds each ciphertext to `driveguard:biometric:v2:<driver_id>`. Tampering with ciphertext, nonce, metadata, or swapping files across driver IDs fails authentication tag verification (`InvalidTag` → `InvalidProfileError`).
- **Fail-Closed Decryption:** Plaintext fallback is disabled during runtime. Legacy `schema_version: 1` files are rejected until migrated. Payloads are decrypted in memory only for authorized biometric operations.

---

## 3. External Persistent Key Management

Resolution priority in `resolve_biometric_key()`:

1. `BIOMETRIC_ENCRYPTION_KEY` environment variable (or `.env` override; `44`-char URL-safe Base64 or `64`-char hex decoding to `32` bytes).
2. External key file at `BIOMETRIC_ENCRYPTION_KEY_PATH`, defaulting outside the repository and database:
   - **Windows:** `%LOCALAPPDATA%\DriveGuard\keys\biometric.key`
   - **Linux / macOS:** `$XDG_CONFIG_HOME/driveguard/keys/biometric.key` or `~/.config/driveguard/keys/biometric.key`

Guarantees:
- Keys are never hardcoded, committed, returned by APIs, or logged (diagnostics expose only a non-reversible 12-char SHA-256 fingerprint).
- Missing or corrupted keys raise `BiometricKeyError` immediately instead of silently regenerating a key and stranding existing encrypted profiles.
- Key files stored directly inside `data/biometrics/` are rejected (`BiometricKeyError`).
- `.gitignore` excludes `.env`, `*.key`, `biometric*.key`, `keys/`, and `data/*`.

---

## 4. Provisioning, Migration & Recovery

Use [scripts/migrate_biometrics.py](../scripts/migrate_biometrics.py) for key setup and idempotent migration of legacy plaintext (`schema_version: 1`) records:

```powershell
# Inspect key status and legacy vs encrypted counts (never prints secret bytes)
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --status

# Generate a persistent external key once (refuses to overwrite existing keys)
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --init-key

# Verify round-trip encryption/decryption without modifying originals
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --dry-run

# Atomically migrate legacy files after verified round-trip decryption
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --migrate
```

- **Atomic Verification:** Each migrated profile is encrypted to `.json.mig.tmp`, read back, decrypted, and verified vector-for-vector (`np.allclose`) before replacing the original. Any error leaves originals untouched. Re-running `--migrate` is idempotent.
- **Backup:** Copy `%LOCALAPPDATA%\DriveGuard\keys\biometric.key` (or `BIOMETRIC_ENCRYPTION_KEY`) to an encrypted password manager or offline vault immediately after `--init-key`.
- **Recovery:** On a new machine or after OS reset, restore `biometric.key` to the external path (or set `BIOMETRIC_ENCRYPTION_KEY` / `BIOMETRIC_ENCRYPTION_KEY_PATH`) before starting the backend.
- **Lost Key:** Encrypted `data/biometrics/*.json` files cannot be decrypted without the original key by design; delete orphaned records and re-enroll drivers with explicit consent.

---

## 5. Threat Model & Limitations

- **Host-Level Trust Boundary:** Encryption at rest protects biometric files against casual inspection, unencrypted backups, and repository leaks without the key file. An attacker with full OS user or admin access on the running host can still access the external key file or live process memory.
- **Operational Metadata:** `data/database/safedrive.db` and geometric calibration JSON files remain unencrypted locally; OS full-disk encryption (BitLocker / FileVault / LUKS) and restrictive file permissions are recommended.
- **Scope:** Local `AES-256-GCM` encryption improves data-at-rest hygiene but does not certify compliance with GDPR, BIPA, HIPAA, or automotive HSM/TPM standards.
