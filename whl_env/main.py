"""Command-line interface for environment data collection."""

import argparse
import sys
from typing import Any, Optional, Sequence

import whl_env
from whl_env import collector, log_capture, output, report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect autonomous-driving environment data.")
    parser.add_argument("-v", "--version", action="version", version=whl_env.__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    snapshot = commands.add_parser("snapshot", help="Collect a read-only environment snapshot.")
    snapshot.add_argument("-o", "--output", default="system_info.json")
    snapshot.add_argument("--platform-id", type=_platform_id,
                          help="Stable identifier for the approved platform profile.")
    environment = snapshot.add_mutually_exclusive_group()
    environment.add_argument("--include-env", dest="redact_env", action="store_false",
                              help="Include environment variable values (may contain secrets).")
    environment.add_argument("--redact-env", dest="redact_env", action="store_true",
                             help="Replace all environment variable values with [REDACTED].")
    snapshot.set_defaults(redact_env=True)

    logs = commands.add_parser("logs", help="Collect bounded local boot logs on request.")
    logs.add_argument("--boot", default="0")
    logs.add_argument("--since", help="Earliest journal timestamp, e.g. '2025-01-01'.")
    logs.add_argument("--max-bytes", type=int, default=1048576)
    logs.add_argument("-o", "--output", default="boot_logs.json")

    bundle = commands.add_parser("bundle", help="Package existing snapshot and logs locally.")
    bundle.add_argument("snapshot")
    bundle.add_argument("logs")
    bundle.add_argument("-o", "--output", required=True)
    for command in (snapshot, logs, bundle):
        command.add_argument("--force", action="store_true",
                             help="Replace an existing output file.")
    return parser


def _platform_id(value: str) -> str:
    if not report.valid_platform_id(value):
        raise argparse.ArgumentTypeError(
            "platform ID must be 1-128 printable characters without surrounding whitespace.")
    return value


def _result_code(result: Any) -> int:
    return 0 if result.get("status") == "ok" else 2


def _run_snapshot(parsed: Any) -> int:
    result = collector.collect_system_info()
    if parsed.platform_id:
        result["metadata"]["platform_id"] = parsed.platform_id
    if parsed.redact_env:
        environment = result["stable"]["environment"]
        if environment["status"] == "ok":
            environment["data"] = {
                name: "[REDACTED]" for name in environment["data"]
            }
    result["metadata"]["environment_values_redacted"] = parsed.redact_env
    incomplete = report.snapshot_incomplete_probes(result)
    output.write_json(result, parsed.output, parsed.force)
    if incomplete:
        print(f"Incomplete probes: {', '.join(incomplete)}", file=sys.stderr)
        return 2
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a requested command and return its documented exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {"snapshot", "logs", "bundle"}
    if not args or (args[0] not in commands and args[0] not in ("-h", "--help", "-v", "--version")):
        args.insert(0, "snapshot")
    parsed = _parser().parse_args(args)

    try:
        if parsed.command == "snapshot":
            return _run_snapshot(parsed)
        if parsed.command == "logs":
            result = log_capture.collect_logs(
                boot=parsed.boot, since=parsed.since, max_bytes=parsed.max_bytes)
            output.write_json(result, parsed.output, parsed.force)
            return _result_code(result)
        report.write_bundle(
            output.read_json(parsed.snapshot), output.read_json(parsed.logs),
            parsed.output, parsed.force)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"whl_env: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
