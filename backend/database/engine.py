"""Thread-safe SQLite SQLAlchemy engine, PRAGMA setup, migrations, and session factory."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, settings as default_settings
import backend.database.models  # noqa: F401  # Register all ORM models on Base.metadata


class DatabaseManager:
    """Manages SQLite engine configuration, Alembic migrations, and short-lived sessions."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        busy_timeout_ms: int | None = None,
        wal_mode: bool | None = None,
        settings: Settings | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.db_path = (db_path or app_settings.database_path).resolve()
        self.busy_timeout_ms = (
            app_settings.database_busy_timeout_ms
            if busy_timeout_ms is None
            else int(busy_timeout_ms)
        )
        self.wal_mode = app_settings.database_wal_mode if wal_mode is None else bool(wal_mode)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = f"sqlite:///{self.db_path.as_posix()}"

        timeout_sec = max(0.5, float(self.busy_timeout_ms) / 1000.0)
        self._engine: Engine = create_engine(
            self.database_url,
            future=True,
            connect_args={
                "timeout": timeout_sec,
                "check_same_thread": False,
            },
        )
        self._register_sqlite_pragmas()
        self._session_factory = sessionmaker(
            bind=self._engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )

    @property
    def engine(self) -> Engine:
        return self._engine

    def _register_sqlite_pragmas(self) -> None:
        busy_ms = self.busy_timeout_ms
        enable_wal = self.wal_mode

        @event.listens_for(self._engine, "connect")
        def _on_connect(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys = ON;")
                cursor.execute(f"PRAGMA busy_timeout = {busy_ms};")
                if enable_wal:
                    try:
                        cursor.execute("PRAGMA journal_mode = WAL;")
                        cursor.execute("PRAGMA synchronous = NORMAL;")
                    except sqlite3.OperationalError:
                        # Fall back cleanly on filesystems or modes without WAL support.
                        pass
            finally:
                cursor.close()

    def initialize(self) -> None:
        """Apply Alembic schema migrations up to head cleanly."""
        migrations_dir = (Path(__file__).resolve().parent / "migrations").resolve()
        ini_path = (Path(__file__).resolve().parent / "alembic.ini").resolve()
        cfg = AlembicConfig(str(ini_path))
        cfg.set_main_option("script_location", str(migrations_dir))
        cfg.set_main_option("sqlalchemy.url", self.database_url)
        cfg.attributes["configure_logger"] = False
        alembic_command.upgrade(cfg, "head")

    def get_pragmas(self) -> dict[str, object]:
        """Inspect active SQLite foreign_keys, journal_mode, and busy_timeout settings."""
        with self._engine.connect() as conn:
            fk = conn.execute(text("PRAGMA foreign_keys;")).scalar_one()
            jm = conn.execute(text("PRAGMA journal_mode;")).scalar_one()
            bt = conn.execute(text("PRAGMA busy_timeout;")).scalar_one()
        return {
            "foreign_keys": int(fk),
            "journal_mode": str(jm).lower(),
            "busy_timeout": int(bt),
        }

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a short-lived transactional database session with automatic rollback."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create_session(self) -> Session:
        """Create a caller-managed short-lived Session."""
        return self._session_factory()

    def dispose(self) -> None:
        """Close pooled SQLite connections cleanly."""
        self._engine.dispose()
