"""Heuristic log analysis helpers, separate from raw log collection."""

from decimal import Decimal
import math
import re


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
