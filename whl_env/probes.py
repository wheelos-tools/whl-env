"""Independent, read-only Linux device and NVIDIA software probes.

Each component has status, source, data and issues fields.  An empty device
list with status "ok" means discovery succeeded and found no devices. "partial"
means usable data was found but some sources failed; "unavailable" means no
source could provide the requested information. Package versions are distro
package versions, not necessarily upstream component versions.
"""

import json
import os
import platform
import re
import subprocess


_TIMEOUT = 5


def _result(status, source, data, issues=None):
    return {"status": status, "source": source, "data": data,
            "issues": issues or []}


def _command(args):
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, timeout=_TIMEOUT,
                                check=False)
    except FileNotFoundError:
        return "unavailable", "", "command not found: " + args[0]
    except subprocess.TimeoutExpired:
        return "error", "", "command timed out: " + args[0]
    except (OSError, UnicodeError, ValueError) as exc:
        return "error", "", "{}: {}".format(args[0], exc)
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip()
                  or "exit {}".format(result.returncode))
        return "error", result.stdout, "{}: {}".format(args[0], detail)
    return "ok", result.stdout, ""


def _read(path):
    try:
        with open(path, encoding="utf-8") as stream:
            return "ok", stream.read().strip(), ""
    except FileNotFoundError:
        return "unavailable", "", "not found: " + path
    except (OSError, UnicodeError, ValueError) as exc:
        return "error", "", "{}: {}".format(path, exc)


def _list(path):
    try:
        return "ok", sorted(os.listdir(path)), ""
    except FileNotFoundError:
        return "unavailable", [], "not found: " + path
    except (OSError, ValueError) as exc:
        return "error", [], "{}: {}".format(path, exc)


def _v4l2():
    root = "/sys/class/video4linux"
    status, names, issue = _list(root)
    if status != "ok":
        return _result(status, [root], [], [issue])
    issues = []
    aliases = {}
    sources = [root]
    for folder in ("/dev/v4l/by-id", "/dev/v4l/by-path"):
        alias_status, entries, alias_issue = _list(folder)
        if alias_status == "error":
            issues.append(alias_issue)
        if alias_status != "ok":
            continue
        sources.append(folder)
        for entry in entries:
            path = os.path.join(folder, entry)
            if os.path.islink(path):
                aliases.setdefault(os.path.realpath(path), []).append(path)
    devices = []
    for name in names:
        if not re.fullmatch(r"video[0-9]+", name):
            continue
        path = "/dev/" + name
        name_path = os.path.join(root, name, "name")
        name_status, label, name_issue = _read(name_path)
        if name_status != "ok":
            issues.append(name_issue)
        sysfs_path = os.path.realpath(os.path.join(root, name))
        symlinks = sorted(aliases.get(os.path.realpath(path), []))
        device_id = next((alias for alias in symlinks
                          if alias.startswith("/dev/v4l/by-id/")),
                         symlinks[0] if symlinks else sysfs_path)
        devices.append({
            "id": device_id,
            "node": path,
            "name": label if name_status == "ok" else None,
            "sysfs_path": sysfs_path,
            "symlinks": symlinks,
        })
    return _result("partial" if issues else "ok", sources, devices, issues)


def _bitrate(info):
    value = info.get("bitrate")
    if value is None and isinstance(info.get("bittiming"), dict):
        value = info["bittiming"].get("bitrate")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return _result("ok", "ip link info_data", value)
    if value is not None:
        return _result("error", "ip link info_data", None,
                       ["invalid CAN bitrate"])
    return _result("unavailable", "ip link info_data", None)


def _can_from_ip(output):
    """Parse CAN links; missing link kinds or undecidable links remain partial."""
    try:
        links = json.loads(output)
        if not isinstance(links, list):
            raise ValueError("expected a JSON array")
        devices, issues = [], []
        for link in links:
            if not isinstance(link, dict):
                raise ValueError("expected link objects")
            linkinfo = link.get("linkinfo", {})
            if not isinstance(linkinfo, dict):
                raise ValueError("invalid linkinfo")
            kind = linkinfo.get("info_kind")
            link_type = link.get("link_type")
            name = link.get("ifname")
            label = name if isinstance(name, str) and name else "<unknown>"
            if kind is not None and (not isinstance(kind, str) or not kind):
                issues.append("{}: invalid link kind".format(label))
                kind = None
            if link_type is not None and (not isinstance(link_type, str) or not link_type):
                issues.append("{}: invalid link type".format(label))
                link_type = None
            is_can_kind = kind in ("can", "vcan", "slcan")
            if not is_can_kind and link_type != "can":
                if link_type is None:
                    issues.append("{}: cannot determine link type".format(label))
                continue
            if kind is None:
                issues.append("{}: CAN interface kind unavailable".format(label))
            if is_can_kind and link_type is not None and link_type != "can":
                issues.append("{}: conflicting CAN link type".format(label))
            info = linkinfo.get("info_data", {})
            if not isinstance(name, str) or not name or not isinstance(info, dict):
                raise ValueError("invalid CAN interface name or info_data")
            bitrate = _bitrate(info)
            devices.append({"id": name, "interface": name, "kind": kind,
                            "operstate": link.get("operstate"),
                            "can_state": info.get("state"),
                            "bitrate_bps": bitrate})
        return devices, issues
    except (ValueError, TypeError) as exc:
        return None, ["invalid ip JSON: " + str(exc)]


def _can_from_sysfs():
    root = "/sys/class/net"
    status, names, issue = _list(root)
    if status != "ok":
        return status, [], [issue]
    devices, issues = [], []
    for name in names:
        type_status, kind, type_issue = _read(os.path.join(root, name, "type"))
        if type_status != "ok":
            issues.append(type_issue)
            continue
        if not re.fullmatch(r"[0-9]+", kind):
            issues.append("invalid interface type: " + name)
            continue
        if kind != "280":
            continue
        state_status, state, state_issue = _read(
            os.path.join(root, name, "operstate"))
        if state_status != "ok":
            issues.append(state_issue)
        devices.append({
            "id": name, "interface": name, "kind": None,
            "operstate": state if state_status == "ok" else None,
            "can_state": None,
            "bitrate_bps": _result("unavailable", "sysfs", None),
        })
    return ("partial" if issues else "ok"), devices, issues


def _socketcan():
    source = "ip -details -json link show"
    status, output, issue = _command(["ip", "-details", "-json", "link", "show"])
    if status == "ok":
        devices, ip_issues = _can_from_ip(output)
        if devices is not None:
            issues = ip_issues + ["{}: {}".format(d["interface"], msg)
                                  for d in devices for msg in d["bitrate_bps"]["issues"]]
            return _result("partial" if issues else "ok", [source], devices, issues)
        status = "error"
    else:
        ip_issues = [issue]
    fallback_status, devices, issues = _can_from_sysfs()
    issues = ip_issues + issues
    if fallback_status in ("ok", "partial"):
        return _result("partial", [source, "/sys/class/net"], devices, issues)
    return _result("error" if "error" in (status, fallback_status) else "unavailable",
                   [source, "/sys/class/net"], [], issues)


def collect_devices():
    """Return devices with IDs from by-id, by-path, sysfs, or CAN interface."""
    if platform.system() != "Linux":
        return {key: _result("unsupported", [], []) for key in ("v4l2", "socketcan")}
    return {"v4l2": _v4l2(), "socketcan": _socketcan()}


def _toolkit():
    sources = ["nvcc --version", "/usr/local/cuda/version.json",
               "/usr/local/cuda/version.txt"]
    issues = []
    status, output, issue = _command(["nvcc", "--version"])
    if status == "ok":
        match = re.search(r"\brelease\s+(\d+\.\d+(?:\.\d+)?)\b", output)
        if match:
            return _result("ok", sources[0], {"version": match.group(1)})
        issues.append("invalid nvcc version output")
    elif status == "error":
        issues.append(issue)
    for path in sources[1:]:
        read_status, output, issue = _read(path)
        if read_status == "error":
            issues.append(issue)
        if read_status != "ok":
            continue
        try:
            if path.endswith(".json"):
                obj = json.loads(output)
                version = obj["cuda"]["version"]
                if not isinstance(version, str) or not re.fullmatch(r"\d+(?:\.\d+)+", version):
                    raise ValueError("invalid version")
            else:
                match = re.search(r"CUDA Version\s+(\d+(?:\.\d+)+)", output)
                if not match:
                    raise ValueError("invalid version")
                version = match.group(1)
            return _result("partial" if issues else "ok", path,
                           {"version": version}, issues)
        except (ValueError, KeyError, TypeError) as exc:
            issues.append("{}: {}".format(path, exc))
    return _result("error" if issues else "unavailable", sources, None, issues)


def _driver():
    source = "nvidia-smi"
    status, output, issue = _command([source])
    if status != "ok":
        if status == "error" and "no devices were found" in issue.lower():
            status = "unavailable"
        return _result(status, source, None, [issue])
    driver = re.search(r"Driver Version:\s*([^\s|]+)", output)
    cuda = re.search(r"CUDA Version:\s*(\d+(?:\.\d+)+)", output)
    if not driver and not cuda:
        return _result("error", source, None, ["invalid nvidia-smi output"])
    return _result("ok", source, {
        "driver_version": driver.group(1) if driver else None,
        "max_supported_cuda_version": cuda.group(1) if cuda else None,
    })


def _packages():
    source = "dpkg-query"
    status, output, issue = _command([
        source, "-W", "-f=${db:Status-Abbrev}\\t${binary:Package}\\t${Version}\\n"
    ])
    if status != "ok":
        return status, [], issue
    packages = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or len(parts[0]) < 2:
            return "error", [], "invalid dpkg-query output"
        if parts[0][:2] == "ii":
            if not parts[1] or not parts[2]:
                return "error", [], "invalid dpkg-query package record"
            packages.append({"name": parts[1], "version": parts[2]})
    return "ok", packages, ""


def _package_result(status, packages, issue, prefixes, exact=()):
    if status != "ok":
        return _result(status, "dpkg-query", [], [issue])
    selected = [p for p in packages if p["name"].split(":")[0] in exact
                or p["name"].split(":")[0].startswith(prefixes)]
    return _result("ok" if selected else "unavailable", "dpkg-query", selected)


def _jetpack(status, packages, issue):
    result = _package_result(status, packages, issue, (), ("nvidia-jetpack",
                                                           "nvidia-l4t-core"))
    path = "/etc/nv_tegra_release"
    read_status, content, read_issue = _read(path)
    data = {"packages": result["data"], "l4t_version": None,
            "release_file": None}
    sources = ["dpkg-query", path]
    issues = list(result["issues"])
    if read_status == "error":
        issues.append(read_issue)
    elif read_status == "ok":
        data["release_file"] = content
        match = re.search(r"^#\s*R(\d+)\s*\(release\),\s*REVISION:\s*(\d+(?:\.\d+)*)",
                          content, re.IGNORECASE)
        if match:
            data["l4t_version"] = match.group(1) + "." + match.group(2)
        else:
            issues.append("invalid L4T release file: " + path)
    has_data = bool(data["packages"] or data["l4t_version"])
    error = status == "error" or read_status == "error" or bool(
        read_status == "ok" and not data["l4t_version"])
    return _result("partial" if has_data and (error or status == "unavailable") else
                   "ok" if has_data else "error" if error else "unavailable",
                   sources, data, issues)


def collect_nvidia_software():
    """Return toolkit, driver support, runtime, TensorRT and JetPack evidence.

    The driver value is the maximum CUDA version reported by nvidia-smi, not
    the installed toolkit or runtime version. Runtime/TensorRT package
    versions are reported without importing or initializing their libraries.
    """
    keys = ("cuda_toolkit", "cuda_driver_api", "cuda_runtime", "tensorrt",
            "jetpack_l4t")
    if platform.system() != "Linux":
        return {key: _result("unsupported", [], None) for key in keys}
    status, packages, issue = _packages()
    return {
        "cuda_toolkit": _toolkit(),
        "cuda_driver_api": _driver(),
        "cuda_runtime": _package_result(status, packages, issue,
                                        ("cuda-cudart-", "libcudart")),
        "tensorrt": _package_result(status, packages, issue,
                                    ("libnvinfer", "tensorrt")),
        "jetpack_l4t": _jetpack(status, packages, issue),
    }
