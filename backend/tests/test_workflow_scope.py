from app.workflow_scope import (
    LIVE_MONITORING_SCOPE,
    OPERATIONS_SCOPE,
    add_dataset_workflow_scope,
    get_dataset_workflow_scope,
)


def test_uploaded_datasets_remain_operations_scoped_even_if_metadata_claims_live() -> None:
    configuration = {"workflow_scope": LIVE_MONITORING_SCOPE}

    assert get_dataset_workflow_scope(configuration, "uploaded") == OPERATIONS_SCOPE
    assert add_dataset_workflow_scope(configuration, "uploaded") == {
        "workflow_scope": OPERATIONS_SCOPE,
    }


def test_legacy_simulator_metadata_is_migrated_to_live_scope() -> None:
    configuration = {
        "simulator_training": {
            "failure_label_source": "built-in simulator failure scenario",
        },
    }

    assert get_dataset_workflow_scope(configuration, "synthetic") == LIVE_MONITORING_SCOPE
    assert add_dataset_workflow_scope(configuration, "synthetic") == {
        "workflow_scope": LIVE_MONITORING_SCOPE,
        "simulator_training": {
            "failure_label_source": "built-in simulator failure scenario",
        },
    }


def test_unmarked_synthetic_dataset_defaults_to_operations_scope() -> None:
    assert get_dataset_workflow_scope({}, "synthetic") == OPERATIONS_SCOPE
