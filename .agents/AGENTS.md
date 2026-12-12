# whl-env goals and engineering guidance

## Product goal

Build `whl-env` as a safe, reproducible, hardware-independent data collector
for autonomous-driving platforms. Its only product responsibility is to
discover and enumerate hardware and software visible to the current host,
preserve the observations, and make it quick to characterize a new platform.
External consumers, including an AI assistant, perform comparisons and
diagnostic interpretation.

Collection comes first. Probe for hardware such as cameras, LiDARs, CAN
interfaces, compute devices, and other relevant sensors, as well as the
software, drivers, firmware, and configuration needed to interpret them.
Report each probe's source, result, and limitations. Startup logs may be
collected as raw, bounded evidence. Extend platform-specific discovery when
generic Linux interfaces cannot identify a device; do not silently treat an
unsupported or inaccessible probe as proof that hardware is absent.

Agent integrations expose three atomic MCP tools: `collect_hardware_info`,
`collect_software_info`, and `collect_system_logs`. Each returns collection
evidence only; the agent performs any later analysis or comparison outside
`whl-env`. The hardware and software tools accept an optional stable
`platform_id`; pass it consistently when captures belong to the same platform.

## Collection contract

- Keep relatively stable identity/configuration separate from dynamic runtime
  state. Record schema/probe versions, capture time, platform ID, and evidence
  provenance so an external reviewer can interpret captures.
- Collection summaries may index probe/source statuses and missing evidence;
  they must not compare captures, evaluate baselines, classify faults, or make
  health conclusions.
- Preserve raw log evidence and its limits. Do not attach heuristic findings
  or recommendations to a capture bundle.
- Same-platform drift and cross-platform capability comparisons are performed
  outside `whl-env`; include stable platform identifiers to support that work.

## Safety and data handling

- Keep discovery read-only and unprivileged by default. Never configure,
  reset, actuate, or otherwise change sensors, buses, clocks, fans, or other
  hardware as part of collection.
- Do not delete or overwrite user data implicitly. Use explicit output paths,
  restrictive file permissions, and safe no-overwrite behavior by default.
- Treat environment values, logs, serial numbers, network addresses, and
  device identifiers as potentially sensitive. Minimize collection and redact
  by default where practical; never upload data implicitly.
- Preserve explicit statuses such as `ok`, `partial`, `unavailable`,
  `permission_denied`, `error`, and `unknown`. Do not turn probe failures into
  success-shaped empty results.

## Implementation priorities

1. Make hardware discovery broad, safe, and well-evidenced, including clear
   limits for generic versus platform-specific probes.
2. Make snapshots versioned, evidence-rich, and useful to external analysis.
3. Validate on real target hardware and containerized deployments in addition
   to unit tests; distinguish host visibility from container visibility.
4. Keep capture output machine-readable and self-describing without embedding
   comparison or diagnosis logic.

## Module boundaries

- Keep `main.py` limited to CLI parsing and dispatch.
- Keep probe orchestration in `collector.py` and OS/device-specific discovery
  in `probes.py` or focused hardware/software probe modules.
- Keep bounded startup-log collection in a focused log-capture module.
- Keep MCP registration in `mcp_server.py` and the three atomic tool
  interfaces in `agent_tools.py`; tools return data and do not write bundles.
- Keep `report.py` limited to validating captured artifacts and building a
  collection index/bundle; do not add comparisons or diagnostic findings.
- Existing baseline and heuristic-diagnosis helpers must not be used by the
  collection CLI or capture-report path.
- Keep JSON/ZIP serialization and safe local file publication in `output.py`.
- Give modules small, explicit interfaces. Do not duplicate probe, log capture,
  or file-writing logic in the CLI.

Do not add features merely because adjacent inventory or observability tools
provide them. Keep `whl-env` focused on safe local environment and startup-log
collection. Never add comparison, diagnosis, online monitoring, remote upload,
or automatic remediation to the collector.
