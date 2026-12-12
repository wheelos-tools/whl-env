"""Build an evidence index for collected environment and startup-log data."""

import hashlib
import json
from typing import Any

import whl_env
from whl_env.output import write_zip


def valid_platform_id(value: Any) -> bool:
    """Return whether a platform profile identifier is safe and well formed."""
    if not isinstance(value, str) or not value or len(value) > 128:
        return False
    return value == value.strip() and value.isprintable()


def incomplete_probes(value: Any, path: str = "") -> list:
    """Return paths for failed, partial, or malformed nested probe envelopes."""
    incomplete = []
    if isinstance(value, dict):
        is_probe = any(key in value for key in
                       ("source", "data", "error", "errors", "issues"))
        if is_probe and "status" not in value:
            incomplete.append(path)
        elif is_probe:
            if value["status"] != "ok" or "data" not in value:
                incomplete.append(path)
            else:
                for key, child in value.items():
                    if key != "source":
                        incomplete.extend(incomplete_probes(
                            child, f"{path}.{key}" if path else key))
        else:
            for key, child in value.items():
                if key != "source":
                    incomplete.extend(incomplete_probes(
                        child, f"{path}.{key}" if path else key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            incomplete.extend(incomplete_probes(child, f"{path}[{index}]"))
    return incomplete


def snapshot_incomplete_probes(snapshot: Any) -> list:
    """Validate top-level snapshot probes and enumerate incomplete evidence."""
    incomplete = []
    for section_name in ("stable", "dynamic"):
        section = snapshot.get(section_name) if isinstance(snapshot, dict) else None
        if not isinstance(section, dict) or not section:
            incomplete.append(section_name)
            continue
        for name, probe in section.items():
            path = f"{section_name}.{name}"
            if (not isinstance(probe, dict) or probe.get("status") != "ok"
                    or "data" not in probe):
                incomplete.append(path)
                continue
            incomplete.extend(incomplete_probes(probe["data"], path + ".data"))
    return incomplete


def _probe_statuses(value: Any, path: str = "") -> dict:
    statuses = {}
    if isinstance(value, dict):
        is_probe = any(key in value for key in
                       ("source", "data", "error", "errors", "issues"))
        if is_probe and "status" in value:
            statuses[path] = value["status"]
        elif is_probe:
            statuses[path] = "malformed"
        for key, child in value.items():
            if key != "source":
                child_path = f"{path}.{key}" if path else key
                statuses.update(_probe_statuses(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            statuses.update(_probe_statuses(child, f"{path}[{index}]"))
    return statuses


def _validate_snapshot(snapshot: Any) -> None:
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != "1.0":
        raise ValueError("Invalid or incompatible snapshot.")
    if (not isinstance(snapshot.get("metadata"), dict)
            or not isinstance(snapshot.get("stable"), dict)
            or not isinstance(snapshot.get("dynamic"), dict)):
        raise ValueError("Malformed snapshot sections.")
    context = snapshot["metadata"].get("context")
    if context is not None and not isinstance(context, dict):
        raise ValueError("Malformed snapshot context.")
    platform_id = snapshot["metadata"].get("platform_id")
    if platform_id is not None and not valid_platform_id(platform_id):
        raise ValueError("Malformed snapshot platform_id.")


def _validate_logs(logs: Any) -> None:
    if not isinstance(logs, dict) or logs.get("status") not in ("ok", "partial"):
        raise ValueError("Invalid log collection: expected status ok or partial.")
    sources = logs.get("sources")
    if not isinstance(sources, list) or not all(
            isinstance(source, dict) and isinstance(source.get("content"), str)
            and isinstance(source.get("source"), str)
            and isinstance(source.get("status"), str) for source in sources):
        raise ValueError("Invalid log collection sources.")
    names = {source["source"] for source in sources}
    if not {"journal", "kernel"}.issubset(names):
        raise ValueError("Log collection must include journal and kernel source results.")


def build_capture_report(snapshot: dict, logs: dict) -> dict:
    """Summarize collection provenance and completeness without analysis."""
    incomplete = snapshot_incomplete_probes(snapshot)
    log_sources = [
        {
            "source": source["source"],
            "status": source["status"],
            "bytes_captured": source.get("bytes_captured", 0),
            "truncated": source.get("truncated", False),
            "permission_limited": source.get("permission_limited", False),
        }
        for source in logs["sources"]
    ]
    context = snapshot["metadata"].get("context")
    if not isinstance(context, dict):
        context = {}
    logs_complete = (
        logs["status"] == "ok"
        and not logs.get("truncated", False)
        and all(source["status"] == "ok" or (source["status"] == "skipped"
                                             and source.get("error")
                                             != "Capture limit reached.")
                for source in logs["sources"]))
    status = "complete" if not incomplete and logs_complete else "partial"
    return {
        "capture_schema_version": "1.0",
        "tool": {"name": "whl-env", "version": whl_env.__version__},
        "purpose": "Collect local environment and startup-log evidence for external analysis.",
        "status": status,
        "snapshot": {
            "schema_version": snapshot["schema_version"],
            "captured_at": snapshot["metadata"].get("captured_at"),
            "platform_id": snapshot["metadata"].get("platform_id"),
            "visibility_scope": context.get("scope"),
            "container_marker": context.get("container_marker"),
            "probe_statuses": _probe_statuses({
                "stable": snapshot["stable"],
                "dynamic": snapshot["dynamic"],
            }),
            "incomplete_probes": incomplete,
        },
        "logs": {
            "status": logs["status"],
            "bytes_captured": logs.get("bytes_captured", 0),
            "truncated": logs.get("truncated", False),
            "sources": log_sources,
        },
        "artifacts": {
            "snapshot": "snapshot.json",
            "logs": "logs.json",
        },
        "notice": (
            "Collection summary only: no comparison, diagnosis, or health "
            "conclusion was performed."),
    }


def write_bundle(snapshot: Any, logs: Any, destination: str,
                 force: bool = False) -> None:
    """Package raw collection artifacts and a status-only capture index."""
    _validate_snapshot(snapshot)
    _validate_logs(logs)
    entries = {
        "snapshot.json": snapshot,
        "logs.json": logs,
        "capture.json": build_capture_report(snapshot, logs),
    }
    encoded = {
        name: (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        .encode("utf-8")
        for name, data in entries.items()
    }
    manifest = {
        "format_version": "1.0",
        "notice": "May contain sensitive environment variables and logs.",
        "files": {name: {"sha256": hashlib.sha256(content).hexdigest(),
                         "size_bytes": len(content)}
                  for name, content in encoded.items()},
    }
    encoded["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    write_zip(encoded, destination, force)
