"""Atomic, read-only collection functions exposed to agent integrations."""

from typing import Any, Dict, Optional

from whl_env import collector, log_capture, report


def _attach_platform_id(capture: Dict[str, Any],
                        platform_id: Optional[str]) -> Dict[str, Any]:
    if platform_id is None:
        return capture
    if not report.valid_platform_id(platform_id):
        raise ValueError("Invalid platform_id.")
    capture["metadata"]["platform_id"] = platform_id
    return capture


def collect_hardware_info(platform_id: Optional[str] = None) -> Dict[str, Any]:
    """Collect visible hardware; platform_id optionally tags the capture."""
    return _attach_platform_id(collector.collect_hardware_info(), platform_id)


def collect_software_info(include_environment_values: bool = False,
                          platform_id: Optional[str] = None) -> Dict[str, Any]:
    """Collect OS, software, package, and environment evidence.

    Environment variable values are redacted unless explicitly requested.
    Supply the same optional platform_id on related captures to identify a platform.
    """
    capture = collector.collect_software_info(include_environment_values)
    return _attach_platform_id(capture, platform_id)


def collect_system_logs(boot: str = "0", since: Optional[str] = None,
                       max_bytes: int = 1048576) -> Dict[str, Any]:
    """Collect bounded raw journal, kernel, and current-boot timing logs."""
    return log_capture.collect_logs(boot=boot, since=since, max_bytes=max_bytes)
