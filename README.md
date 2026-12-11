# whl-env

`whl-env` collects a read-only hardware and software environment snapshot for
autonomous-driving systems, compares snapshots, and checks explicit expectations.
Optional local log collection and rule-based diagnostics provide evidence for
investigation; they do not prove that a vehicle or system is healthy.

## Installation

Python 3.8+ and Linux are the primary target. Install with `pip install .`.
`psutil` is required; NVIDIA GPU inventory uses NVML when available. External
tools such as `lsblk`, `ip`, `dpkg-query`, `nvcc` and `journalctl` are optional:
missing tools, unavailable devices and permission failures are reported in the
result. No command implicitly runs `sudo`, changes device settings, or uploads
data.

## Snapshot

```bash
whl_env -o system_info.json
# Equivalent; redact all environment variable values:
whl_env snapshot --redact-env -o system_info.json
```

The versioned JSON contains `metadata`, `stable` and `dynamic` sections. Each
probe records its status, source, data or error. Information includes CPU,
memory, disks, network, PCI/USB, V4L2 camera nodes, SocketCAN, OS and packages.
CUDA toolkit, driver-reported CUDA support, CUDA runtime packages, TensorRT and
JetPack/L4T are separate observations; a package version is not proof of the
loaded runtime version. Camera IDs prefer `/dev/v4l/by-id` or `by-path` links.
Network cameras and vendor-specific sensors may require additional tooling.

The snapshot describes what the **current process** can see. A container may
not see the host's devices, software or logs. An unavailable probe does not mean
that a device is absent. Live memory usage, root filesystem usage and network
and CAN states are in `dynamic` and excluded from snapshot comparison. CPU counts and memory size do
not necessarily reflect container cgroup quotas; process CPU affinity is
reported separately where supported. Filesystem usage
of other mounts is not currently collected.

Environment variables are collected by default and may contain credentials.
Output files are created with mode `0600`; `--redact-env` replaces all values,
not just recognized secrets. Review snapshots and logs before sharing or
providing them to an AI tool. Use `-o -` only when stdout is a safe destination.

## Compare and check

```bash
whl_env compare previous.json current.json -o changes.json
whl_env check current.json baseline.json -o check.json
```

Comparison ignores `metadata` and `dynamic`; device lists use stable IDs when
available. Incomplete probes are `unknown`, not equal. A baseline is an
explicit set of expectations, never generated automatically from the host:

```json
{
  "schema_version": "1.0",
  "rules": [
    {"id": "cores", "path": "stable.cpu.data.logical_cores",
     "op": "min", "value": 4, "required": true},
    {"id": "memory", "path": "stable.memory.data.total_bytes",
     "op": "min", "value": 8589934592, "required": true},
    {"id": "can0", "path": "stable.devices.data.socketcan.data",
     "op": "contains", "value": {"interface": "can0"}, "required": true}
  ]
}
```

Operators are `eq`, `min`, `max`, and `contains`. A missing value or
unavailable required probe is `unknown`; an optional rule can be `skipped` or
`warning`. The report includes the expected value, actual value and evidence
path. Rules may also explicitly check `dynamic` fields such as
`dynamic.memory.data.available_bytes`. A passing result means only that the
specified rules passed.

## Logs and diagnostics

Log capture is opt-in and may require journal permissions. Set an appropriate
time and size bound; historical kernel messages depend on retained journal data.

```bash
whl_env logs --boot=-1 --since '2025-01-01' --max-bytes 1048576 -o logs.json
whl_env diagnose logs.json -o diagnosis.json
# Optional threshold, in seconds; no universal slow-boot threshold is assumed:
whl_env diagnose logs.json --boot-warn-seconds 30 -o diagnosis.json
whl_env bundle system_info.json logs.json --baseline baseline.json -o report.zip
```

The log collector bounds total captured bytes and command time, records
truncation and failures, and does not request elevated privileges. Diagnosis
reports possible issues with source lines; an empty report is not proof of
health. The local bundle contains the snapshot, logs, diagnosis, optional
baseline and check result, plus a SHA-256 manifest. It is not automatically
redacted or uploaded.

Commands return `0` for a completed operation or passing check, `1` for a
detected difference, failed expectation or diagnostic finding, `2` for
incomplete/unknown results or warnings, and `3` for input or execution errors.
Snapshot exit `2` still leaves a usable JSON file with per-probe statuses.
Bundle exit `0` confirms only that the archive was written.

The existing Jetson `whl_env/runtime/resource.py` is a separate, opt-in
monitor. Diagnose performance using measurements from the relevant workload;
this tool does not automatically optimize system settings.

## Development

Run `python -m unittest discover -s tests -v`. Tests use simulated logs and
hardware interfaces; a passing test suite does not replace validation on
the target vehicle, Jetson, or container environment.
