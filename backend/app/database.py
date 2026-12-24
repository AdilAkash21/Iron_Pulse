from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import DATABASE_PATH


class Base(DeclarativeBase):
    pass


DATABASE_URL = f"sqlite:///{DATABASE_PATH}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    import app.models  # noqa: F401
    Path(DATABASE_PATH.parent).mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    _migrate_existing_schema()


def _migrate_existing_schema() -> None:
    migrations = {
        "datasets": {
            "task_type": "VARCHAR DEFAULT 'classification'",
            "scanner_version": "INTEGER DEFAULT 1",
            "capabilities_json": "TEXT DEFAULT '[]'",
            "rul_schema_json": "TEXT DEFAULT '{}'",
            "validation_status": "VARCHAR DEFAULT 'validated'",
            "file_size_bytes": "INTEGER DEFAULT 0",
            "configuration_json": "TEXT DEFAULT '{}'",
            "split_role": "VARCHAR DEFAULT 'custom'",
            "generation_metadata_json": "TEXT DEFAULT '{}'",
        },
        "experiments": {
            "model_version": "VARCHAR DEFAULT '1'",
            "source_fingerprint": "VARCHAR",
            "decision_threshold": "FLOAT DEFAULT 0.5",
        },
        "predictions": {
            "risk_category": "VARCHAR",
        },
        "machines": {
            "name": "VARCHAR",
            "equipment_type": "VARCHAR",
            "location": "VARCHAR",
            "current_run_started_at": "DATETIME",
            "cumulative_runtime_seconds": "FLOAT NOT NULL DEFAULT 0",
            "runtime_updated_at": "DATETIME",
        },
    }
    with engine.begin() as connection:
        for table, columns in migrations.items():
            existing_columns = {
                row[1] for row in connection.exec_driver_sql(f"PRAGMA table_info({table})")
            }
            for name, definition in columns.items():
                if name not in existing_columns:
                    connection.exec_driver_sql(
                        f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                    )
