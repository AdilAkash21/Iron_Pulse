from __future__ import annotations

from typing import Any

OPERATIONS_SCOPE = "operations"
LIVE_MONITORING_SCOPE = "live_monitoring"
WORKFLOW_SCOPES = {OPERATIONS_SCOPE, LIVE_MONITORING_SCOPE}


def get_dataset_workflow_scope(configuration: Any, source: str) -> str:
    if source != "synthetic" or not isinstance(configuration, dict):
        return OPERATIONS_SCOPE

    explicit_scope = configuration.get("workflow_scope")
    if explicit_scope in WORKFLOW_SCOPES:
        return explicit_scope

    simulator_training = configuration.get("simulator_training")
    if isinstance(simulator_training, dict) and (
        simulator_training.get("failure_label_source")
        == "built-in simulator failure scenario"
        or simulator_training.get("rul_training_data") is True
    ):
        return LIVE_MONITORING_SCOPE

    return OPERATIONS_SCOPE


def add_dataset_workflow_scope(configuration: Any, source: str) -> dict[str, Any]:
    result = dict(configuration) if isinstance(configuration, dict) else {}
    result["workflow_scope"] = get_dataset_workflow_scope(result, source)
    return result
