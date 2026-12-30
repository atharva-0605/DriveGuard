
# Biometric Security

DriveGuard encrypts stored facial embeddings using AES-256-GCM. Biometric processing takes place locally, and raw enrollment images and videos are not stored.

## Data Storage

| Data | Storage | Protection |
| --- | --- | --- |
| Facial embeddings | `data/biometrics/` | AES-256-GCM encryption |
| Driver and session records | SQLite database | Local storage |
| Calibration settings | `data/calibration/` and `data/attention_calibration/` | Local JSON files |

## Encryption

- AES-256-GCM with a 256-bit encryption key.
- A random 12-byte nonce for each encryption operation.
- Encrypted profiles are bound to their respective driver IDs.
- Invalid or tampered profiles are rejected.
- Missing or invalid encryption keys prevent biometric decryption.

The encryption key is stored separately from the biometric profiles and outside the repository.

## Key Management

Default key locations:

- **Windows:** `%LOCALAPPDATA%\DriveGuard\keys\biometric.key`
- **Linux/macOS:** `~/.config/driveguard/keys/biometric.key` (or under `$XDG_CONFIG_HOME`)

Custom key configuration is supported through:

- `BIOMETRIC_ENCRYPTION_KEY`
- `BIOMETRIC_ENCRYPTION_KEY_PATH`

Keys, environment files, and local biometric records are excluded from Git.

## Setup & Migration

Run these commands from the project root:

```powershell
# Check encryption status
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --status

# Initialize the encryption key
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --init-key

# Verify legacy profile migration
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --dry-run

# Migrate legacy plaintext profiles
.\.venv\Scripts\python.exe scripts\migrate_biometrics.py --migrate
```

Migration verifies encrypted profiles before replacing the original files. Existing encryption keys are not overwritten.

## Backup & Recovery

- Back up the encryption key in a secure, encrypted location.
- Never commit or publicly share the key.
- Restore the original key before accessing existing biometric profiles on another machine.
- If the key is permanently lost, existing encrypted profiles cannot be recovered. Drivers must be re-enrolled with their consent after safely removing the inaccessible profiles.

## Limitations

- Encryption protects stored biometric profiles, not the entire local database.
- Operational records and calibration files remain unencrypted.
- An attacker with access to the running process or encryption key may access biometric data.
- Full-disk encryption and restrictive file permissions are recommended.
