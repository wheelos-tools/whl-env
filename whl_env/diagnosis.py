"""Opt-in, read-only local log collection and heuristic diagnostics.

``collect_logs`` returns a JSON-serializable mapping with the requested limits,
overall status, and a list of source results. Each source reports its status,
error, content and truncation; an empty successful result does not prove that
no logs exist. ``diagnose_logs`` returns possible findings, not root causes.
No files are created and neither function runs automatically.
"""

from decimal import Decimal
import math
import os
import re
import selectors
import subprocess
import time


_BOOT = re.compile(r"(?:[+-]?[0-9]+|[0-9a-fA-F]{32}|"
                   r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\Z")
_BOOT_ID = re.compile(r"(?:[0-9a-fA-F]{32}|"
                      r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\Z")
_PERMISSION_WARNING = re.compile(
    r"\bnot\s+seeing\s+messages\s+from\s+other\s+users\s+and\s+the\s+system\b|"
    r"\b(?:permission denied|access denied|operation not permitted|"
    r"insufficient permissions)\b", re.I)
_MAX_BYTES = 16 * 1024 * 1024
_TIMEOUT = 5
_ENV = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LC_ALL": "C",
    "SYSTEMD_PAGER": "cat",
    "PAGER": "cat",
    "SYSTEMD_COLORS": "0",
}


def _is_current_boot(boot):
    if re.fullmatch(r"[+-]?0+", boot):
        return True
    if not _BOOT_ID.fullmatch(boot):
        return False
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as boot_file:
            current_id = boot_file.read(37).strip()
    except (OSError, UnicodeError):
        return False
    return bool(_BOOT_ID.fullmatch(current_id)) and (
        boot.replace("-", "").lower() == current_id.replace("-", "").lower())


def _run_command(command, limit, timeout=_TIMEOUT):
    """Run a fixed-argument command with bounded stdout/stderr and duration."""
    result = {"status": "ok", "error": None, "content": "", "truncated": False}
    chunks = {"stdout": bytearray(), "stderr": bytearray()}
    process = None
    selector = selectors.DefaultSelector()
    deadline = time.monotonic() + timeout
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, shell=False, env=_ENV, bufsize=0,
        )
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        used = 0
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            for key, _ in selector.select(remaining):
                data = os.read(key.fileobj.fileno(), min(65536, limit - used + 1))
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                keep = data[:limit - used]
                chunks[key.data].extend(keep)
                used += len(keep)
                if len(data) > len(keep):
                    result["status"] = "truncated"
                    result["truncated"] = True
                    break
            if result["truncated"]:
                break
        if not result["truncated"]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            returncode = process.wait(timeout=remaining)
            if returncode:
                result["status"] = "error"
                result["error"] = "Command exited with status {}.".format(returncode)
    except FileNotFoundError:
        result["status"] = "unavailable"
        result["error"] = "Command not found: {}.".format(command[0])
    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
        result["error"] = "Command timed out after {} seconds.".format(timeout)
    except OSError as exc:
        result["status"] = "error"
        result["error"] = "Command failed: {}.".format(exc)
    finally:
        selector.close()
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
            process.stderr.close()
    result["content"] = bytes(chunks["stdout"]).decode("utf-8", "ignore")
    result["stderr"] = bytes(chunks["stderr"]).decode("utf-8", "ignore")
    result["bytes_captured"] = sum(len(chunk) for chunk in chunks.values())
    return result


def collect_logs(boot="0", since=None, max_bytes=1048576):
    """Collect the selected journal and kernel logs, and current boot timing.

    ``boot`` accepts an integer offset or a complete systemd boot ID. ``since``
    is passed as one option value to journalctl/dmesg. ``max_bytes`` bounds the
    combined raw stdout and stderr captured from all commands (up to 16 MiB).
    Each applicable source receives a rounded-up equal share of the remaining
    budget, recorded as ``limit_bytes``; unused bytes go to later sources.
    Log sources with explicit permission warnings are marked
    ``permission_limited`` and cannot yield an overall complete result.
    Each command has the same timeout. Historical boot kernel logs come from
    the journal, never the current dmesg. Timing and critical-chain data are
    collected only for a current offset or a boot ID matching the local boot
    ID, and are clues rather than proof of a bottleneck or root cause. If the
    local boot ID cannot be read, a requested boot ID is treated as historical.
    Invalid arguments raise ValueError before any command is started.
    """
    if not isinstance(boot, str) or len(boot) > 64 or not _BOOT.fullmatch(boot):
        raise ValueError("boot must be an integer offset or complete boot ID")
    if since is not None:
        if (not isinstance(since, str) or not since or len(since) > 128
                or not since.isprintable() or not since.strip()
                or since.lstrip().startswith("-")):
            raise ValueError("invalid since value")
    if (isinstance(max_bytes, bool) or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= _MAX_BYTES):
        raise ValueError("max_bytes must be between 1 and {}".format(_MAX_BYTES))

    current = _is_current_boot(boot)
    journal = ["journalctl", "--no-pager", "--output=short-iso", "--boot=" + boot]
    kernel = (["dmesg", "--time-format=iso"] if current else
              ["journalctl", "--no-pager", "--output=short-iso",
               "--kernel", "--boot=" + boot])
    if since is not None:
        journal.append("--since=" + since)
        kernel.append("--since=" + since)
    requests = [
        ("journal", journal, True),
        ("kernel", kernel, True),
        ("boot_time", ["systemd-analyze", "time"], current),
        ("critical_chain", ["systemd-analyze", "critical-chain"], current),
    ]
    sources = []
    remaining = max_bytes
    remaining_sources = sum(1 for _, _, applicable in requests if applicable)
    for name, command, applicable in requests:
        limit = 0
        if not applicable:
            item = {"status": "skipped", "error": "Only available for the current boot.",
                    "content": "", "stderr": "", "truncated": False, "bytes_captured": 0}
        elif remaining == 0:
            item = {"status": "skipped", "error": "Capture limit reached.",
                    "content": "", "stderr": "", "truncated": False, "bytes_captured": 0}
        else:
            limit = (remaining + remaining_sources - 1) // remaining_sources
            item = _run_command(command, limit)
            remaining -= item["bytes_captured"]
        permission_limited = bool(
            name in ("journal", "kernel")
            and _PERMISSION_WARNING.search(item["stderr"]))
        if permission_limited and item["status"] == "ok":
            item["status"] = "partial"
        if applicable:
            remaining_sources -= 1
        item["source"] = name
        item["limit_bytes"] = limit
        item["permission_limited"] = permission_limited
        sources.append(item)

    truncated = any(item["truncated"] or item["error"] == "Capture limit reached."
                    for item in sources)
    status = "ok" if all(item["status"] in ("ok", "skipped") for item in sources) else "partial"
    if truncated:
        status = "partial"
    return {"boot": boot, "since": since, "max_bytes": max_bytes,
            "bytes_captured": max_bytes - remaining, "truncated": truncated,
            "status": status, "sources": sources}


_RULES = (
    ("can_bus_off", re.compile(r"\bbus[\s_-]*off\b", re.I),
     "Possible CAN bus-off; verify the interface and surrounding events."),
    ("service_failure", re.compile(
        r"\bfailed to start\b|\b[\w@.:-]+\.service\b.*\bfailed\b|"
        r"\bservice\b.*\bfailed\b", re.I),
     "Possible service failure; inspect the unit and surrounding events."),
    ("device_load_failure", re.compile(
        r"\bfailed to (?:load|initialize|probe)\b|"
        r"\b(?:device|driver|module)\b.*\b(?:failed|failure)\b|"
        r"\bfailed\b.*\b(?:device|driver|module)\b", re.I),
     "Possible device or driver loading failure; inspect surrounding events."),
    ("error", re.compile(r"\berror\b", re.I),
     "Possible error reported in the log; inspect its context."),
)

_STARTUP_LINE = re.compile(r"^\s*Startup finished\b[^=\r\n]*=\s*(.*?)\s*$")
_DURATION_PART = re.compile(r"([0-9]+(?:\.[0-9]+)?)(ms|min|h|s)")
_DURATION_FACTORS = {"h": Decimal(3600), "min": Decimal(60),
                     "s": Decimal(1), "ms": Decimal("0.001")}


def _startup_seconds(line):
    match = _STARTUP_LINE.fullmatch(line)
    if not match:
        return None
    duration = match.group(1)
    pos = 0
    units = set()
    total = Decimal(0)
    while pos < len(duration):
        while pos < len(duration) and duration[pos].isspace():
            pos += 1
        if pos == len(duration):
            break
        part = _DURATION_PART.match(duration, pos)
        if not part or part.group(2) in units:
            return None
        units.add(part.group(2))
        total += Decimal(part.group(1)) * _DURATION_FACTORS[part.group(2)]
        pos = part.end()
    return total if units and math.isfinite(float(total)) else None


def boot_time_available(logs):
    """Whether an untruncated, successfully collected boot time can be parsed."""
    for source in logs.get("sources", []):
        if (source.get("source") == "boot_time" and source.get("status") == "ok"
                and not source.get("truncated")):
            return any(len(line) <= 512 and _startup_seconds(line) is not None
                       for line in source.get("content", "").splitlines())
    return False


def diagnose_logs(logs, boot_warn_seconds=None):
    """Return possible findings; never infer overall health.

    An optional positive finite int or float threshold enables a comparison of
    successfully collected systemd-analyze boot time. A slow_boot finding has
    the original evidence line, threshold_seconds and actual_seconds. Invalid
    thresholds raise ValueError; missing, truncated, or unparseable timing data
    is not a pass. Findings from permission-limited sources are marked, and an
    empty findings list never proves that collection or diagnosis was complete.
    """
    if boot_warn_seconds is not None and (
            isinstance(boot_warn_seconds, bool)
            or not isinstance(boot_warn_seconds, (int, float))
            or boot_warn_seconds <= 0
            or (isinstance(boot_warn_seconds, float)
                and not math.isfinite(boot_warn_seconds))):
        raise ValueError("boot_warn_seconds must be a positive finite number")
    findings = []
    seen = set()
    if boot_warn_seconds is not None:
        threshold = (Decimal(boot_warn_seconds) if isinstance(boot_warn_seconds, int)
                     else Decimal(str(boot_warn_seconds)))
        for source in logs.get("sources", []):
            if (source.get("source") != "boot_time"
                    or source.get("status", "ok") != "ok"
                    or source.get("truncated")):
                continue
            for line in source.get("content", "").splitlines():
                if len(line) > 512:
                    continue
                seconds = _startup_seconds(line)
                if seconds is None:
                    continue
                if seconds > threshold:
                    findings.append({
                        "kind": "slow_boot",
                        "message": "Possible slow boot; inspect startup timing and context.",
                        "source": "boot_time",
                        "evidence": line,
                        "threshold_seconds": boot_warn_seconds,
                        "actual_seconds": float(seconds),
                    })
                break
            else:
                continue
            break
    for source in logs.get("sources", []):
        name = source.get("source", "unknown")
        if name not in ("journal", "kernel"):
            continue
        for line in source.get("content", "").splitlines():
            for kind, pattern, message in _RULES:
                if pattern.search(line):
                    evidence = line[:512]
                    key = (kind, name, evidence)
                    if key not in seen:
                        seen.add(key)
                        finding = {"kind": kind, "message": message,
                                   "source": name, "evidence": evidence}
                        if source.get("permission_limited"):
                            finding["permission_limited"] = True
                        findings.append(finding)
                        if len(findings) >= 100:
                            return findings
    return findings
