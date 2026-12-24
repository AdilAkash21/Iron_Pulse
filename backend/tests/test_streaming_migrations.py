import sqlite3
from pathlib import Path

from sqlalchemy import create_engine, inspect

from app import database


def test_streaming_schema_is_additive_and_preserves_existing_dataset_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "existing.sqlite3"
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            "CREATE TABLE datasets ("
            "id INTEGER PRIMARY KEY, "
            "name TEXT NOT NULL, "
            "file_path TEXT NOT NULL, "
            "source TEXT, "
            "row_count INTEGER, "
            "feature_count INTEGER, "
            "created_at DATETIME)"
        )
        connection.execute(
            "INSERT INTO datasets "
            "(id, name, file_path, source, row_count, feature_count) "
            "VALUES (41, 'legacy', 'legacy.csv', 'uploaded', 17, 4)"
        )
        connection.commit()
    finally:
        connection.close()

    isolated_engine = create_engine(f"sqlite:///{database_path}")
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)
    monkeypatch.setattr(database, "engine", isolated_engine)

    database.init_db()

    inspector = inspect(isolated_engine)
    expected_tables = {
        "datasets",
        "experiments",
        "predictions",
        "drift_monitors",
        "drift_batches",
        "machines",
        "streaming_sessions",
        "streaming_predictions",
        "machine_health",
        "sensor_summaries",
        "machine_alerts",
        "diagnostic_readings",
        "raw_sensor_readings",
    }
    with sqlite3.connect(database_path) as connection:
        saved = connection.execute(
            "SELECT id, name, file_path, row_count, feature_count "
            "FROM datasets WHERE id = 41"
        ).fetchone()

    assert expected_tables.issubset(set(inspector.get_table_names()))
    assert saved == (41, "legacy", "legacy.csv", 17, 4)
    assert "task_type" in {
        column["name"] for column in inspector.get_columns("datasets")
    }
    assert "configuration_json" in {
        column["name"] for column in inspector.get_columns("datasets")
    }
    machine_columns = {
        column["name"] for column in inspector.get_columns("machines")
    }
    assert {"name", "equipment_type", "location"} <= machine_columns
    isolated_engine.dispose()
