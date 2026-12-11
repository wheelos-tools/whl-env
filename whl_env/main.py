"""Command-line interface for environment snapshots and diagnostics."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Optional, Sequence

import whl_env
from whl_env import baseline as baseline_module
from whl_env import collector, diagnosis


def _write_json(data: Any, destination: str) -> None:
    if destination == "-":
        json.dump(data, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return

    path = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix=".whl-env-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect and inspect autonomous-driving environments.")
    parser.add_argument("-v", "--version", action="version", version=whl_env.__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    snapshot = commands.add_parser("snapshot", help="Collect a read-only environment snapshot.")
    snapshot.add_argument("-o", "--output", default="system_info.json")
    snapshot.add_argument("--redact-env", action="store_true",
                          help="Replace all environment variable values with [REDACTED].")

    compare = commands.add_parser("compare", help="Compare stable fields of two snapshots.")
    compare.add_argument("old")
    compare.add_argument("new")
    compare.add_argument("-o", "--output", default="-")

    check = commands.add_parser("check", help="Check a snapshot against an explicit baseline.")
    check.add_argument("snapshot")
    check.add_argument("baseline")
    check.add_argument("-o", "--output", default="-")

    logs = commands.add_parser("logs", help="Collect bounded local boot logs on request.")
    logs.add_argument("--boot", default="0")
    logs.add_argument("--since", help="Earliest journal timestamp, e.g. '2025-01-01'.")
    logs.add_argument("--max-bytes", type=int, default=1048576)
    logs.add_argument("-o", "--output", default="boot_logs.json")

    diagnose = commands.add_parser("diagnose", help="Find possible issues in collected logs.")
    diagnose.add_argument("logs")
    diagnose.add_argument("--boot-warn-seconds", type=float,
                          help="Optional user-defined boot duration warning threshold.")
    diagnose.add_argument("-o", "--output", default="-")

    bundle = commands.add_parser("bundle", help="Package existing snapshot and logs locally.")
    bundle.add_argument("snapshot")
    bundle.add_argument("logs")
    bundle.add_argument("--baseline", help="Optional baseline to include its check result.")
    bundle.add_argument("--boot-warn-seconds", type=float)
    bundle.add_argument("-o", "--output", required=True)
    return parser


def _result_code(result: Any) -> int:
    overall = result.get("overall", result.get("status", "unknown"))
    if overall in ("pass", "ok", "equal"):
        return 0
    if overall in ("fail", "different", "changed"):
        return 1
    return 2


def _incomplete_probes(value: Any, path: str = "") -> list:
    incomplete = []
    if isinstance(value, dict):
        if ("status" in value and any(key in value for key in ("data", "error", "errors", "issues"))
                and value["status"] != "ok"):
            incomplete.append(path)
        else:
            for key, child in value.items():
                if key != "source":
                    incomplete.extend(_incomplete_probes(
                        child, f"{path}.{key}" if path else key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            incomplete.extend(_incomplete_probes(child, f"{path}[{index}]"))
    return incomplete


def _validate_logs(logs: Any) -> None:
    if not isinstance(logs, dict) or logs.get("status") not in ("ok", "partial"):
        raise ValueError("Invalid log collection: expected status ok or partial.")
    if not isinstance(logs.get("sources"), list) or not all(
            isinstance(source, dict) and isinstance(source.get("content"), str)
            and isinstance(source.get("source"), str)
            and isinstance(source.get("status"), str) for source in logs["sources"]):
        raise ValueError("Invalid log collection sources.")
    if not {"journal", "kernel"}.issubset({source["source"] for source in logs["sources"]}):
        raise ValueError("Log collection must include journal and kernel source results.")


def _diagnose(logs: Any, boot_warn_seconds: Optional[float] = None) -> dict:
    _validate_logs(logs)
    findings = diagnosis.diagnose_logs(logs, boot_warn_seconds=boot_warn_seconds)
    evidence = [source for source in logs["sources"]
                if source["source"] in ("journal", "kernel")]
    complete = (logs["status"] == "ok" and
                all(source["status"] == "ok" for source in evidence) and
                any(source["content"].strip() for source in evidence))
    result = {
        "status": "ok" if complete else "partial",
        "findings": findings,
        "findings_limit_reached": len(findings) >= 100,
        "note": ("Findings are possible issues, not proof of root cause or system health. "
                 "Empty or inaccessible logs do not establish health."),
    }
    if boot_warn_seconds is not None:
        available = diagnosis.boot_time_available(logs)
        result["boot_time_check"] = {
            "status": "evaluated" if available else "unknown",
            "threshold_seconds": boot_warn_seconds,
        }
        if not available:
            result["status"] = "partial"
    return result


def _write_bundle(snapshot: Any, logs: Any, destination: str,
                  baseline: Any = None, boot_warn_seconds: Optional[float] = None) -> None:
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != "1.0":
        raise ValueError("Invalid or incompatible snapshot.")
    report = _diagnose(logs, boot_warn_seconds)
    entries = {
        "snapshot.json": snapshot,
        "logs.json": logs,
        "diagnosis.json": report,
    }
    if baseline is not None:
        entries["baseline.json"] = baseline
        entries["check.json"] = baseline_module.check_snapshot(snapshot, baseline)
    encoded = {name: (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
               .encode("utf-8") for name, data in entries.items()}
    manifest = {
        "format_version": "1.0",
        "notice": "May contain sensitive environment variables and logs.",
        "files": {name: {"sha256": hashlib.sha256(content).hexdigest(),
                         "size_bytes": len(content)}
                  for name, content in encoded.items()},
    }
    encoded["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    path = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix=".whl-env-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w+b") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, content in encoded.items():
                    archive.writestr(name, content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a requested command and return its documented exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {"snapshot", "compare", "check", "logs", "diagnose", "bundle"}
    if not args or (args[0] not in commands and args[0] not in ("-h", "--help", "-v", "--version")):
        args.insert(0, "snapshot")
    parsed = _parser().parse_args(args)

    try:
        if parsed.command == "snapshot":
            result = collector.collect_system_info()
            if parsed.redact_env:
                environment = result["stable"]["environment"]
                if environment["status"] == "ok":
                    environment["data"] = {name: "[REDACTED]" for name in environment["data"]}
            incomplete = (_incomplete_probes(result["stable"], "stable") +
                          _incomplete_probes(result["dynamic"], "dynamic"))
            _write_json(result, parsed.output)
            if incomplete:
                print(f"Incomplete probes: {', '.join(incomplete)}", file=sys.stderr)
                return 2
            return 0
        if parsed.command == "compare":
            result = baseline_module.compare_snapshots(
                _read_json(parsed.old), _read_json(parsed.new))
        elif parsed.command == "check":
            result = baseline_module.check_snapshot(
                _read_json(parsed.snapshot), _read_json(parsed.baseline))
        elif parsed.command == "logs":
            result = diagnosis.collect_logs(boot=parsed.boot, since=parsed.since,
                                            max_bytes=parsed.max_bytes)
        elif parsed.command == "diagnose":
            result = _diagnose(_read_json(parsed.logs), parsed.boot_warn_seconds)
            _write_json(result, parsed.output)
            if result["findings"]:
                return 1
            return _result_code(result)
        else:
            baseline = _read_json(parsed.baseline) if parsed.baseline else None
            _write_bundle(_read_json(parsed.snapshot), _read_json(parsed.logs), parsed.output,
                          baseline, parsed.boot_warn_seconds)
            return 0
        _write_json(result, parsed.output)
        return _result_code(result)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"whl_env: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
