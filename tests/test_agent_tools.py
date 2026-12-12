import unittest
from unittest import mock

from whl_env import agent_tools


class AgentToolTests(unittest.TestCase):
    def test_hardware_tool_returns_hardware_capture_only(self):
        capture = {"stable": {"cpu": {"status": "ok"}}, "dynamic": {}}
        with mock.patch("whl_env.collector.collect_hardware_info",
                        return_value=capture) as collect:
            self.assertIs(agent_tools.collect_hardware_info(), capture)
        collect.assert_called_once_with()

    def test_hardware_tool_attaches_validated_platform_id(self):
        capture = {"metadata": {}}
        with mock.patch("whl_env.collector.collect_hardware_info",
                        return_value=capture):
            result = agent_tools.collect_hardware_info("orin-devkit-a")
        self.assertIs(result, capture)
        self.assertEqual(result["metadata"]["platform_id"], "orin-devkit-a")

    def test_tools_reject_invalid_platform_ids(self):
        with mock.patch("whl_env.collector.collect_hardware_info",
                        return_value={"metadata": {}}):
            with self.assertRaises(ValueError):
                agent_tools.collect_hardware_info(" ")

    def test_software_tool_redacts_environment_values_by_default(self):
        capture = {"stable": {"environment": {"data": {"TOKEN": "[REDACTED]"}}}}
        with mock.patch("whl_env.collector.collect_software_info",
                        return_value=capture) as collect:
            self.assertIs(agent_tools.collect_software_info(), capture)
        collect.assert_called_once_with(False)

    def test_software_tool_requires_explicit_opt_in_for_environment_values(self):
        with mock.patch("whl_env.collector.collect_software_info",
                        return_value={}) as collect:
            agent_tools.collect_software_info(include_environment_values=True)
        collect.assert_called_once_with(True)

    def test_software_tool_attaches_platform_id(self):
        capture = {"metadata": {}}
        with mock.patch("whl_env.collector.collect_software_info",
                        return_value=capture):
            agent_tools.collect_software_info(platform_id="orin-devkit-a")
        self.assertEqual(capture["metadata"]["platform_id"], "orin-devkit-a")

    def test_logs_tool_forwards_capture_limits(self):
        capture = {"status": "partial", "sources": []}
        with mock.patch("whl_env.log_capture.collect_logs",
                        return_value=capture) as collect:
            self.assertIs(agent_tools.collect_system_logs(
                boot="-1", since="2025-01-01", max_bytes=4096), capture)
        collect.assert_called_once_with(
            boot="-1", since="2025-01-01", max_bytes=4096)


if __name__ == "__main__":
    unittest.main()
