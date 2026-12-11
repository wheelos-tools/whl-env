import json
import subprocess
import unittest
from unittest import mock

from whl_env import probes


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class DeviceProbeTests(unittest.TestCase):
    @mock.patch("whl_env.probes.platform.system", return_value="Darwin")
    def test_unsupported(self, _system):
        with mock.patch("whl_env.probes.subprocess.run") as run:
            result = probes.collect_devices()
        self.assertEqual(result["v4l2"]["status"], "unsupported")
        self.assertEqual(result["socketcan"]["status"], "unsupported")
        run.assert_not_called()

    @mock.patch("whl_env.probes.platform.system", return_value="Linux")
    @mock.patch("whl_env.probes.subprocess.run", return_value=completed("[]"))
    @mock.patch("whl_env.probes.os.listdir")
    def test_empty_devices_are_success(self, listdir, _run, _system):
        def listing(path):
            if path == "/sys/class/video4linux":
                return []
            raise FileNotFoundError(path)
        listdir.side_effect = listing
        result = probes.collect_devices()
        self.assertEqual(result["v4l2"]["status"], "ok")
        self.assertEqual(result["v4l2"]["data"], [])
        self.assertEqual(result["socketcan"]["status"], "ok")
        self.assertEqual(result["socketcan"]["data"], [])
        json.dumps(result)

    @mock.patch("whl_env.probes.os.path.islink", return_value=True)
    @mock.patch("whl_env.probes.os.path.realpath")
    @mock.patch("whl_env.probes.os.listdir")
    def test_video_name_and_stable_links(self, listdir, realpath, _islink):
        def listing(path):
            return {
                "/sys/class/video4linux": ["video2", "not-video"],
                "/dev/v4l/by-id": ["usb-camera-z", "usb-camera"],
                "/dev/v4l/by-path": ["pci-camera"],
            }[path]
        listdir.side_effect = listing
        realpath.side_effect = lambda path: (
            "/dev/video2" if path.startswith("/dev/v4l/") else path)
        with mock.patch("builtins.open", mock.mock_open(read_data="Camera\n")):
            result = probes._v4l2()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"][0]["name"], "Camera")
        self.assertEqual(result["data"][0]["id"], "/dev/v4l/by-id/usb-camera")
        self.assertEqual(result["data"][0]["symlinks"],
                         ["/dev/v4l/by-id/usb-camera",
                          "/dev/v4l/by-id/usb-camera-z",
                          "/dev/v4l/by-path/pci-camera"])

    def test_video_id_by_path_then_sysfs_with_duplicate_names(self):
        listings = {"/sys/class/video4linux": ["video0", "video1"],
                    "/dev/v4l/by-id": [],
                    "/dev/v4l/by-path": ["pci-camera"]}
        def realpath(path):
            if path == "/dev/v4l/by-path/pci-camera":
                return "/dev/video0"
            if path.startswith("/sys/class/video4linux/"):
                return path.replace("/sys/class/video4linux/", "/sys/devices/camera/")
            return path
        with mock.patch("whl_env.probes.os.listdir", side_effect=listings.get), \
             mock.patch("whl_env.probes.os.path.islink", return_value=True), \
             mock.patch("whl_env.probes.os.path.realpath", side_effect=realpath), \
             mock.patch("builtins.open", mock.mock_open(read_data="Same camera")):
            result = probes._v4l2()
        self.assertEqual(result["data"][0]["id"], "/dev/v4l/by-path/pci-camera")
        self.assertEqual(result["data"][1]["id"], "/sys/devices/camera/video1")
        self.assertEqual(result["data"][0]["name"], result["data"][1]["name"])
        self.assertNotEqual(result["data"][0]["id"], result["data"][1]["id"])

    def test_video_permission_error_not_empty_success(self):
        with mock.patch("whl_env.probes.os.listdir", side_effect=PermissionError("denied")):
            result = probes._v4l2()
        self.assertEqual(result["status"], "error")
        self.assertIn("denied", result["issues"][0])

    @mock.patch("whl_env.probes.subprocess.run")
    def test_can_ip_details_and_bitrate(self, run):
        run.return_value = completed(json.dumps([
            {"ifname": "eth0", "link_type": "ether",
             "linkinfo": {"info_kind": "veth"}},
            {"ifname": "can0", "operstate": "UP", "linkinfo": {
                "info_kind": "can", "info_data": {
                    "state": "ERROR-ACTIVE", "bittiming": {"bitrate": 500000}}}},
            {"ifname": "vcan0", "operstate": "UNKNOWN",
             "linkinfo": {"info_kind": "vcan"}},
        ]))
        result = probes._socketcan()
        self.assertEqual(result["status"], "ok")
        self.assertEqual([device["id"] for device in result["data"]],
                         ["can0", "vcan0"])
        self.assertEqual(result["data"][0]["can_state"], "ERROR-ACTIVE")
        self.assertEqual(result["data"][0]["bitrate_bps"]["data"], 500000)
        self.assertEqual(result["data"][1]["bitrate_bps"]["status"], "unavailable")

    def test_can_link_type_without_kind_is_not_lost(self):
        output = json.dumps([
            {"ifname": "can0", "link_type": "can", "operstate": "DOWN"},
            {"ifname": "vcan0", "link_type": "can",
             "linkinfo": {"info_kind": "vcan"}},
            {"ifname": "eth0", "link_type": "ether"},
        ])
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed(output)):
            result = probes._socketcan()
        self.assertEqual(result["status"], "partial")
        self.assertEqual([device["id"] for device in result["data"]], ["can0", "vcan0"])
        self.assertIsNone(result["data"][0]["kind"])
        self.assertEqual(result["data"][0]["operstate"], "DOWN")
        self.assertEqual(result["data"][0]["bitrate_bps"]["status"], "unavailable")
        self.assertEqual(result["data"][1]["kind"], "vcan")
        self.assertIn("kind unavailable", result["issues"][0])

    def test_can_unknown_link_type_does_not_claim_complete(self):
        output = json.dumps([
            {"ifname": "mystery0"},
            {"ifname": "can0", "linkinfo": {"info_kind": "can"}},
        ])
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed(output)):
            result = probes._socketcan()
        self.assertEqual(result["status"], "partial")
        self.assertEqual([device["id"] for device in result["data"]], ["can0"])
        self.assertIn("mystery0: cannot determine link type", result["issues"])

    def test_can_unknown_kind_with_can_link_type_is_kept(self):
        output = json.dumps([{"ifname": "vxcan0", "link_type": "can",
                              "linkinfo": {"info_kind": "vxcan"}}])
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed(output)):
            result = probes._socketcan()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"][0]["kind"], "vxcan")
        self.assertEqual(result["data"][0]["id"], "vxcan0")

    def test_non_can_link_type_does_not_produce_device(self):
        output = json.dumps([{"ifname": "eth0", "link_type": "ether"}])
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed(output)):
            result = probes._socketcan()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"], [])

    def test_can_invalid_data_and_fallback(self):
        with mock.patch("whl_env.probes.subprocess.run",
                        return_value=completed('{"not":"an array"}')), \
             mock.patch("whl_env.probes.os.listdir", return_value=["can0", "eth0"]), \
             mock.patch("builtins.open", side_effect=[
                 mock.mock_open(read_data="280").return_value,
                 mock.mock_open(read_data="up").return_value,
                 mock.mock_open(read_data="1").return_value]):
            result = probes._socketcan()
        self.assertEqual(result["status"], "partial")
        self.assertIn("invalid ip JSON", result["issues"][0])
        self.assertEqual(result["data"][0]["interface"], "can0")
        self.assertEqual(result["data"][0]["id"], "can0")
        self.assertEqual(result["data"][0]["bitrate_bps"]["status"], "unavailable")

    def test_can_timeout_is_explicit_with_fallback(self):
        with mock.patch("whl_env.probes.subprocess.run",
                        side_effect=subprocess.TimeoutExpired("ip", 5)), \
             mock.patch("whl_env.probes.os.listdir", return_value=[]):
            result = probes._socketcan()
        self.assertEqual(result["status"], "partial")
        self.assertIn("timed out", result["issues"][0])

    def test_can_missing_command_and_inaccessible_sysfs(self):
        with mock.patch("whl_env.probes.subprocess.run", side_effect=FileNotFoundError()), \
             mock.patch("whl_env.probes.os.listdir", side_effect=PermissionError("denied")):
            result = probes._socketcan()
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["issues"]), 2)

    def test_can_invalid_bitrate_is_reported(self):
        output = json.dumps([{"ifname": "can0", "linkinfo": {
            "info_kind": "can", "info_data": {"bitrate": "wrong"}}}])
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed(output)):
            result = probes._socketcan()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["data"][0]["bitrate_bps"]["status"], "error")

    def test_can_invalid_sysfs_type_is_reported(self):
        with mock.patch("whl_env.probes.os.listdir", return_value=["can0"]), \
             mock.patch("builtins.open", mock.mock_open(read_data="not-a-type")):
            status, devices, issues = probes._can_from_sysfs()
        self.assertEqual(status, "partial")
        self.assertEqual(devices, [])
        self.assertIn("invalid interface type", issues[0])


class NvidiaSoftwareProbeTests(unittest.TestCase):
    @mock.patch("whl_env.probes.platform.system", return_value="Linux")
    @mock.patch("whl_env.probes.subprocess.run")
    def test_distinct_sources_and_versions(self, run, _system):
        def command(args, **_kwargs):
            if args[0] == "dpkg-query":
                return completed(
                    "ii \tcuda-cudart-12-4\t12.4.99-1\n"
                    "ii \tlibnvinfer10:arm64\t10.3.0-1\n"
                    "ii \tnvidia-jetpack\t6.1-b123\n"
                    "rc \tlibcudart-old\t1.0\n")
            if args[0] == "nvcc":
                return completed("Cuda compilation tools, release 12.5, V12.5.40")
            return completed("| Driver Version: 550.54 | CUDA Version: 12.4 |")
        run.side_effect = command
        def open_file(path, **_kwargs):
            if path == "/etc/nv_tegra_release":
                return mock.mock_open(
                    read_data="# R36 (release), REVISION: 4.3, GCID: 1\n").return_value
            raise FileNotFoundError(path)
        with mock.patch("builtins.open", side_effect=open_file):
            result = probes.collect_nvidia_software()
        self.assertEqual(result["cuda_toolkit"]["data"]["version"], "12.5")
        self.assertEqual(result["cuda_driver_api"]["data"]["max_supported_cuda_version"], "12.4")
        self.assertEqual(result["cuda_runtime"]["data"],
                         [{"name": "cuda-cudart-12-4", "version": "12.4.99-1"}])
        self.assertEqual(result["tensorrt"]["data"][0]["version"], "10.3.0-1")
        self.assertEqual(result["jetpack_l4t"]["data"]["l4t_version"], "36.4.3")
        json.dumps(result)

    def test_toolkit_file_fallback_after_bad_command_output(self):
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed("garbage")), \
             mock.patch("builtins.open", mock.mock_open(
                 read_data='{"cuda": {"version": "12.6.1"}}')):
            result = probes._toolkit()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["data"]["version"], "12.6.1")
        self.assertIn("invalid nvcc", result["issues"][0])

    def test_toolkit_malformed_file_is_error(self):
        with mock.patch("whl_env.probes.subprocess.run", side_effect=FileNotFoundError()), \
             mock.patch("builtins.open", side_effect=[
                 mock.mock_open(read_data="{").return_value, FileNotFoundError()]):
            result = probes._toolkit()
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["data"])

    def test_no_nvidia_devices_and_missing_packages(self):
        with mock.patch("whl_env.probes.subprocess.run",
                        return_value=completed("No devices were found", returncode=1)):
            result = probes._driver()
        self.assertEqual(result["status"], "unavailable")
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed("")):
            status, packages, issue = probes._packages()
        self.assertEqual(probes._package_result(status, packages, issue,
                                                ("libcudart",))["status"], "unavailable")

    def test_package_output_error_and_timeout(self):
        with mock.patch("whl_env.probes.subprocess.run", return_value=completed("bad")):
            status, packages, issue = probes._packages()
        self.assertEqual(status, "error")
        self.assertIn("invalid", issue)
        with mock.patch("whl_env.probes.subprocess.run",
                        side_effect=subprocess.TimeoutExpired("dpkg-query", 5)):
            status, packages, issue = probes._packages()
        self.assertEqual(status, "error")
        self.assertIn("timed out", issue)

    def test_l4t_file_without_package_database(self):
        with mock.patch("builtins.open", mock.mock_open(
                read_data="# R35 (release), REVISION: 4.1\n")):
            result = probes._jetpack("unavailable", [], "command not found")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["data"]["l4t_version"], "35.4.1")

    @mock.patch("whl_env.probes.platform.system", return_value="Windows")
    def test_unsupported(self, _system):
        with mock.patch("whl_env.probes.subprocess.run") as run:
            result = probes.collect_nvidia_software()
        self.assertTrue(all(item["status"] == "unsupported" for item in result.values()))
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
