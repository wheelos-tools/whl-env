# whl-env

`whl-env` is a read-only collector for hardware, software, and optional startup
log evidence on autonomous-driving platforms. It records observations and
collection status for external review. It does not compare platforms, diagnose
logs, or claim that a system or vehicle is healthy.

## Agent tools (MCP)

On Python 3.10+, install the optional MCP integration with
`pip install '.[agent]'`, then configure the agent's MCP client to launch
`whl-env-mcp` over stdio. For clients accepting command-based MCP server
configuration, the entry is:

```json
{
  "mcpServers": {
    "whl-env": {
      "command": "whl-env-mcp"
    }
  }
}
```

The server exposes exactly three read-only tools:

- `collect_hardware_info`: hardware inventory, device probes, and visible
  runtime state. Accepts an optional `platform_id`.
- `collect_software_info`: OS, software/package inventory, and environment
  variables. Values are redacted by default; set
  `include_environment_values=true` only when their contents are needed.
  Accepts the same optional `platform_id`.
- `collect_system_logs`: bounded raw journal, kernel (`dmesg` where applicable),
  and current-boot timing logs. `boot`, `since`, and `max_bytes` limit capture.

Each call returns machine-readable collection data and probe/source statuses;
the MCP tools do not write files, create bundles, compare results, or analyze
logs. Agent-side analysis and comparison are outside this project's scope.
Pass a stable platform ID consistently to the hardware and software tools when
you want the returned captures to be associated with the same platform.

## Installation

Python 3.8+ and Linux are the primary target. Install with `pip install .`.
`psutil` is required; NVIDIA GPU inventory uses NVML when available. External
tools such as `lsblk`, `ip`, `dpkg-query`, `nvcc` and `journalctl` are optional:
missing tools, unavailable devices and permission failures are reported in the
result. No command implicitly runs `sudo`, changes device settings, or uploads
data.

## Environment snapshot

```bash
whl_env snapshot --platform-id orin-devkit-a -o system_info.json
# Environment values are redacted by default; include them only when required:
whl_env snapshot --platform-id orin-devkit-a --include-env -o system_info.json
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
and CAN states are in `dynamic`. CPU counts and memory size do not necessarily
reflect container cgroup quotas; process CPU affinity is reported separately
where supported. Filesystem usage of other mounts is not currently collected.

Environment variable names are collected, but values are redacted by default.
`--include-env` opts in to collecting all values, which may contain credentials;
`--redact-env` remains available as an explicit redaction option. Output files
are created with mode `0600` and existing files are not replaced unless
`--force` is supplied. Review snapshots and logs before sharing or providing
them to an AI tool. Use `-o -` only when stdout is a safe destination.

## Startup log collection and capture bundle

Log capture is opt-in and may require journal permissions. Set an appropriate
time and size bound; historical kernel messages depend on retained journal data.

```bash
whl_env logs --boot=-1 --since '2025-01-01' --max-bytes 1048576 -o logs.json
whl_env bundle system_info.json logs.json -o capture.zip
```

The log collector bounds total captured bytes and command time, records
truncation and failures, and does not request elevated privileges. The bundle
contains raw `snapshot.json` and `logs.json`, a `capture.json` index with
capture time, platform ID, per-probe/source statuses and incomplete evidence
paths, plus a SHA-256 manifest. The index is not a comparison or diagnosis.
Environment variable values are redacted by default, but logs and device
identifiers may still contain sensitive information. The bundle is local and
is never uploaded.

Snapshot and log collection return `0` when collection is complete and `2`
when probes or log sources are incomplete; the JSON still records each status.
Input and execution errors return `3`. Bundle exit `0` confirms only that the
collection artifacts were packaged.

The existing Jetson `whl_env/runtime/resource.py` is a separate, opt-in
monitor. Diagnose performance using measurements from the relevant workload;
this tool does not automatically optimize system settings.

## Development

Run `python -m unittest discover -s tests -v`. Tests use simulated logs and
hardware interfaces; a passing test suite does not replace validation on
the target vehicle, Jetson, or container environment.
