"""Opt-in, bounded collection of local startup logs."""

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
    if re.fullmatch(r"[+-]?[0-9]+", boot) and int(boot) == 0:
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
                result["error"] = f"Command exited with status {returncode}."
    except FileNotFoundError:
        result["status"] = "unavailable"
        result["error"] = f"Command not found: {command[0]}."
    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
        result["error"] = f"Command timed out after {timeout} seconds."
    except OSError as exc:
        result["status"] = "error"
        result["error"] = f"Command failed: {exc}."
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
    """Collect selected journal and kernel logs within a shared byte/time budget."""
    if not isinstance(boot, str) or len(boot) > 64 or not _BOOT.fullmatch(boot):
        raise ValueError("boot must be an integer offset or complete boot ID")
    if since is not None:
        if (not isinstance(since, str) or not since or len(since) > 128
                or not since.isprintable() or not since.strip()
                or since.lstrip().startswith("-")):
            raise ValueError("invalid since value")
    if (isinstance(max_bytes, bool) or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= _MAX_BYTES):
        raise ValueError(f"max_bytes must be between 1 and {_MAX_BYTES}")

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
