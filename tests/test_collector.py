import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from whl_env import collector


class ProbeTests(unittest.TestCase):
    def test_gpu_falls_back_to_nvidia_smi_when_nvml_is_unsupported(self):
        nvml = types.ModuleType("pynvml")

        class NvmlError(Exception):
            pass

        nvml.NVMLError = NvmlError
        nvml.nvmlInit = mock.Mock()
        nvml.nvmlDeviceGetCount = mock.Mock(
            side_effect=NvmlError("Not Supported"))
        nvml.nvmlShutdown = mock.Mock()
        output = ("Orin (nvgpu), GPU-test, [N/A], 540.4.0\n"
                  "Test GPU, GPU-test-2, 1024, 540.4.0\n")
        command = [
            "nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
        with mock.patch.dict("sys.modules", {"pynvml": nvml}), \
                mock.patch.object(collector, "_command", return_value=output) as run:
            result = collector._gpu()
        self.assertEqual(result["inventory_source"], "nvidia-smi")
        self.assertEqual(result["driver_version"], "540.4.0")
        self.assertEqual(result["devices"][0]["model"], "Orin (nvgpu)")
        self.assertIsNone(result["devices"][0]["memory_bytes"])
        self.assertEqual(result["devices"][1]["memory_bytes"], 1024 * 1024 * 1024)
        nvml.nvmlShutdown.assert_called_once_with()
        run.assert_called_once_with(command)

    def test_errors_are_reported_without_claiming_success(self):
        def fail():
            raise PermissionError("not allowed")

        result = collector._probe(fail, "test")
        self.assertEqual(result["status"], "permission_denied")
        self.assertIn("not allowed", result["error"])
        self.assertNotIn("data", result)

    def test_missing_tool_is_unavailable(self):
        with mock.patch("whl_env.collector.shutil.which", return_value=None):
            result = collector._probe(lambda: collector._command(["missing"]), "test")
        self.assertEqual(result["status"], "unavailable")

    def test_cpu_affinity_reports_process_visible_set(self):
        with mock.patch.object(collector.os, "sched_getaffinity", return_value={4, 2}):
            result = collector._cpu_affinity()
        self.assertEqual(result, {"logical_cpus": [2, 4], "logical_core_count": 2})

    def test_snapshot_isolates_failed_probes_and_is_serializable(self):
        with mock.patch.object(collector, "_cpu", side_effect=ValueError("broken cpu")):
            snapshot = collector.collect_system_info()
        self.assertEqual(snapshot["schema_version"], "1.0")
        self.assertEqual(snapshot["stable"]["cpu"]["status"], "error")
        self.assertEqual(snapshot["stable"]["memory"]["status"], "ok")
        json.dumps(snapshot)

    def test_software_collection_redacts_environment_values_by_default(self):
        patches = (
            mock.patch.object(collector, "_os_info", return_value={}),
            mock.patch.object(collector, "collect_nvidia_software", return_value={}),
            mock.patch.object(collector, "_packages", return_value={}),
        )
        with mock.patch.dict(collector.os.environ, {"TOKEN": "secret"}, clear=True):
            with patches[0], patches[1], patches[2]:
                redacted = collector.collect_software_info()
                included = collector.collect_software_info(include_environment_values=True)
        self.assertEqual(redacted["stable"]["environment"]["data"],
                         {"TOKEN": "[REDACTED]"})
        self.assertTrue(redacted["metadata"]["environment_values_redacted"])
        self.assertEqual(included["stable"]["environment"]["data"], {"TOKEN": "secret"})
        self.assertFalse(included["metadata"]["environment_values_redacted"])

    def test_device_attribute_failure_is_partial_not_silent(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "device0").mkdir()
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
                result = collector._sysfs_devices(root, ("vendor",))
        self.assertEqual(result["devices"][0]["status"], "partial")
        self.assertIn("denied", result["devices"][0]["errors"]["vendor"])

    def test_can_configuration_and_runtime_state_are_separate(self):
        devices = {"status": "ok", "data": {"socketcan": {
            "status": "ok", "source": "test", "data": [{
                "id": "can0", "interface": "can0", "kind": "can",
                "operstate": "UP", "can_state": "ERROR-ACTIVE",
                "bitrate_bps": {"status": "ok", "data": 500000}}]}}}
        state = collector._split_can_state(devices)
        config = devices["data"]["socketcan"]["data"][0]
        self.assertNotIn("operstate", config)
        self.assertNotIn("can_state", config)
        self.assertEqual(config["bitrate_bps"]["data"], 500000)
        self.assertEqual(state["data"][0]["can_state"], "ERROR-ACTIVE")


if __name__ == "__main__":
    unittest.main()
