"""Read-only, best-effort collection of an environment snapshot."""

import csv
import datetime
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict

import whl_env
from whl_env.probes import collect_devices, collect_nvidia_software


def _psutil():
    # Keep optional probe failures isolated if an installation is incomplete.
    import psutil  # pylint: disable=import-outside-toplevel
    return psutil


def _cpu() -> Dict[str, Any]:
    psutil = _psutil()

    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in ("model name", "Hardware", "Processor"):
                model = value.strip()
                break
    except OSError:
        pass
    return {
        "model": model or platform.processor() or None,
        "architecture": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
    }


def _memory() -> Dict[str, Any]:
    psutil = _psutil()

    memory = psutil.virtual_memory()
    return {"total_bytes": memory.total}


def _memory_usage() -> Dict[str, Any]:
    psutil = _psutil()

    memory = psutil.virtual_memory()
    return {"available_bytes": memory.available, "used_percent": memory.percent}


def _cpu_affinity() -> Dict[str, Any]:
    if not hasattr(os, "sched_getaffinity"):
        raise ProbeUnavailable("CPU affinity is not supported on this platform")
    cpus = sorted(os.sched_getaffinity(0))
    return {"logical_cpus": cpus, "logical_core_count": len(cpus)}


def _root_filesystem() -> Dict[str, Any]:
    psutil = _psutil()
    usage = psutil.disk_usage("/")
    return {"mount_point": "/", "total_bytes": usage.total,
            "used_bytes": usage.used, "free_bytes": usage.free,
            "used_percent": usage.percent}


def _os_info() -> Dict[str, Any]:
    result = {
        "system": platform.system(),
        "architecture": platform.machine(),
        "kernel_release": platform.release(),
        "kernel_version": platform.version(),
        "python_version": platform.python_version(),
    }
    try:
        result["distribution"] = platform.freedesktop_os_release()
    except (AttributeError, OSError):
        result["distribution"] = None
    return result


def _gpu_from_nvidia_smi() -> Dict[str, Any]:
    output = _command([
        "nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    devices = []
    driver_version = None
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 4 or not row[0].strip() or not row[1].strip():
            raise ProbeUnavailable("Invalid nvidia-smi GPU inventory output")
        name, uuid, memory_mib, driver = (value.strip() for value in row)
        devices.append({
            "id": uuid,
            "model": name,
            "memory_bytes": int(memory_mib) * 1024 * 1024 if memory_mib.isdecimal() else None,
        })
        if driver_version is None:
            driver_version = driver if driver and driver.upper() != "N/A" else None
    if not devices:
        raise ProbeUnavailable("nvidia-smi returned no GPU inventory")
    return {
        "inventory_source": "nvidia-smi",
        "driver_version": driver_version,
        "devices": sorted(devices, key=lambda device: device["id"]),
    }


def _gpu_from_nvml(pynvml: Any) -> Dict[str, Any]:
    pynvml.nvmlInit()
    try:
        devices = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            pci = pynvml.nvmlDeviceGetPciInfo(handle)
            devices.append({
                "id": _text(pci.busId),
                "model": _text(pynvml.nvmlDeviceGetName(handle)),
                "memory_bytes": pynvml.nvmlDeviceGetMemoryInfo(handle).total,
            })
        return {
            "inventory_source": "NVML",
            "driver_version": _text(pynvml.nvmlSystemGetDriverVersion()),
            "devices": sorted(devices, key=lambda device: device["id"]),
        }
    finally:
        pynvml.nvmlShutdown()


def _gpu() -> Dict[str, Any]:
    try:
        import pynvml  # pylint: disable=import-outside-toplevel
    except ImportError:
        return _gpu_from_nvidia_smi()
    try:
        return _gpu_from_nvml(pynvml)
    except pynvml.NVMLError:
        return _gpu_from_nvidia_smi()


def _text(value: Any) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def _disk() -> Dict[str, Any]:
    output = _command(["lsblk", "--bytes", "--json", "--output",
                       "NAME,PATH,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL,VENDOR"])
    return json.loads(output)


def _network() -> Dict[str, Any]:
    psutil = _psutil()

    interfaces = []
    stats = psutil.net_if_stats()
    for name, addresses in sorted(psutil.net_if_addrs().items()):
        interfaces.append({
            "name": name,
            "addresses": sorted(
                ({"family": str(address.family), "address": address.address}
                 for address in addresses),
                key=lambda address: (address["family"], address["address"]),
            ),
            "mtu": stats[name].mtu if name in stats else None,
        })
    return {"interfaces": interfaces}


def _network_state() -> Dict[str, Any]:
    psutil = _psutil()

    return {"interfaces": [{"name": name, "is_up": info.isup}
                           for name, info in sorted(psutil.net_if_stats().items())]}


def _sysfs_devices(directory: str, attributes: tuple) -> Dict[str, Any]:
    root = Path(directory)
    if not root.exists():
        raise ProbeUnavailable(f"{directory} is not accessible")
    devices = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        device = {"id": entry.name}
        for attribute in attributes:
            path = entry / attribute
            try:
                device[attribute] = path.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                device[attribute] = None
            except OSError as exc:
                device[attribute] = None
                device["status"] = "partial"
                device.setdefault("errors", {})[attribute] = str(exc)
        devices.append(device)
    return {"devices": devices}


def _command(args: list, timeout: int = 10) -> str:
    if not shutil.which(args[0]):
        raise ProbeUnavailable(f"{args[0]} is not installed")
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                                check=False, errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise ProbeUnavailable(f"{args[0]} timed out") from exc
    if result.returncode:
        raise ProbeUnavailable(f"{args[0]} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def _packages() -> Dict[str, Any]:
    if shutil.which("dpkg-query"):
        output = _command(["dpkg-query", "-W", "-f=${db:Status-Abbrev}\\t${Package}=${Version}\\n"])
        packages = []
        for line in output.splitlines():
            status, separator, package = line.partition("\t")
            if not separator:
                raise ValueError("Invalid dpkg-query package record")
            if status.startswith("ii"):
                packages.append(package)
        return {"manager": "dpkg", "packages": sorted(packages)}
    if shutil.which("rpm"):
        output = _command(["rpm", "-qa", "--queryformat", "%{NAME}=%{VERSION}-%{RELEASE}\n"])
        return {"manager": "rpm", "packages": sorted(output.splitlines())}
    raise ProbeUnavailable("no supported package manager found")


class ProbeUnavailable(Exception):
    """A probe cannot obtain data on this system."""


def _probe(function: Callable[[], Any], source: str) -> Dict[str, Any]:
    try:
        return {"status": "ok", "source": source, "data": function()}
    except PermissionError as exc:
        return {"status": "permission_denied", "source": source, "error": str(exc)}
    except ProbeUnavailable as exc:
        return {"status": "unavailable", "source": source, "error": str(exc)}
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        return {"status": "error", "source": source, "error": str(exc)}
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {"status": "error", "source": source,
                "error": f"{type(exc).__name__}: {exc}"}


def _split_can_state(devices: Dict[str, Any]) -> Dict[str, Any]:
    if devices["status"] != "ok":
        return {key: value for key, value in devices.items() if key != "data"}
    can = devices["data"]["socketcan"]
    state = {key: value for key, value in can.items() if key != "data"}
    state["data"] = []
    for interface in can.get("data", []):
        state["data"].append({
            "id": interface["id"],
            "interface": interface["interface"],
            "operstate": interface.pop("operstate", None),
            "can_state": interface.pop("can_state", None),
        })
    return state


def _metadata() -> Dict[str, Any]:
    return {
        "hostname": platform.node(),
        "scope": "current process namespaces; host visibility is not guaranteed",
        "container_marker": Path("/.dockerenv").exists(),
    }


def _collect_hardware() -> tuple:
    hardware_probes = {
        "cpu": (_cpu, "psutil, /proc/cpuinfo"),
        "memory": (_memory, "psutil"),
        "disks": (_disk, "lsblk"),
        "gpu": (_gpu, "NVML or nvidia-smi"),
        "network": (_network, "psutil"),
        "pci": (lambda: _sysfs_devices(
            "/sys/bus/pci/devices", ("vendor", "device", "class")), "sysfs"),
        "usb": (lambda: _sysfs_devices(
            "/sys/bus/usb/devices",
            ("idVendor", "idProduct", "manufacturer", "product", "serial")), "sysfs"),
        "devices": (collect_devices, "sysfs, ip"),
    }
    dynamic_probes = {
        "cpu_affinity": (_cpu_affinity, "sched_getaffinity"),
        "memory": (_memory_usage, "psutil"),
        "root_filesystem": (_root_filesystem, "psutil"),
        "network": (_network_state, "psutil"),
    }
    stable = {name: _probe(fn, source)
              for name, (fn, source) in hardware_probes.items()}
    can_state = _split_can_state(stable["devices"])
    dynamic = {name: _probe(fn, source)
               for name, (fn, source) in dynamic_probes.items()}
    dynamic["canbus"] = can_state
    return stable, dynamic


def _collect_software(include_environment_values: bool) -> Dict[str, Any]:
    environment = dict(sorted(os.environ.items()))
    if not include_environment_values:
        environment = {name: "[REDACTED]" for name in environment}
    probes = {
        "os": (_os_info, "platform, /etc/os-release"),
        "nvidia_software": (collect_nvidia_software, "local NVIDIA tools and packages"),
        "packages": (_packages, "package manager"),
        "environment": (lambda: environment, "process environment"),
    }
    return {name: _probe(fn, source) for name, (fn, source) in probes.items()}


def _snapshot(metadata: Dict[str, Any], stable: Dict[str, Any],
              dynamic: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "metadata": {
            "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tool_version": whl_env.__version__,
            "context": metadata,
        },
        "stable": stable,
        "dynamic": dynamic,
    }


def collect_hardware_info() -> Dict[str, Any]:
    """Collect hardware inventory and runtime state without software probes."""
    stable, dynamic = _collect_hardware()
    return _snapshot(_metadata(), stable, dynamic)


def collect_software_info(include_environment_values: bool = False) -> Dict[str, Any]:
    """Collect software inventory and environment names; redact values by default."""
    stable = _collect_software(include_environment_values)
    snapshot = _snapshot(_metadata(), stable, {})
    snapshot["metadata"]["environment_values_redacted"] = (
        not include_environment_values)
    return snapshot


def collect_system_info() -> Dict[str, Any]:
    """Collect hardware and software probes without modifying system state."""
    hardware, dynamic = _collect_hardware()
    software = _collect_software(include_environment_values=True)
    return _snapshot(_metadata(), {**hardware, **software}, dynamic)
