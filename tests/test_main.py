import contextlib
import hashlib
import io
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from whl_env import main, output as output_module, report


def snapshot():
    return {
        "schema_version": "1.0",
        "metadata": {},
        "stable": {
            "cpu": {"status": "ok", "source": "test", "data": {"logical_cores": 4}},
            "environment": {"status": "ok", "source": "test", "data": {"TOKEN": "secret"}},
            "devices": {"status": "ok", "source": "test", "data": {
                "v4l2": {"status": "unavailable", "data": [], "issues": []}}},
        },
        "dynamic": {},
    }


class CommandLineTests(unittest.TestCase):
    def test_cli_exposes_collection_commands_only(self):
        with contextlib.redirect_stdout(io.StringIO()) as help_text:
            with self.assertRaises(SystemExit) as exit_info:
                main.main(["--help"])
        self.assertEqual(exit_info.exception.code, 0)
        self.assertIn("{snapshot,logs,bundle}", help_text.getvalue())

    def test_snapshot_redacts_and_reports_nested_incomplete_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            with mock.patch("whl_env.collector.collect_system_info", return_value=snapshot()), \
                    contextlib.redirect_stderr(io.StringIO()) as errors:
                status = main.main(["--platform-id", "orin-devkit-a", "-o", str(path)])
            self.assertEqual(status, 2)
            self.assertIn("stable.devices.data.v4l2", errors.getvalue())
            output = json.loads(path.read_text())
            self.assertEqual(output["stable"]["environment"]["data"]["TOKEN"], "[REDACTED]")
            self.assertTrue(output["metadata"]["environment_values_redacted"])
            self.assertEqual(output["metadata"]["platform_id"], "orin-devkit-a")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_environment_values_require_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            with mock.patch("whl_env.collector.collect_system_info", return_value=snapshot()), \
                    contextlib.redirect_stderr(io.StringIO()):
                status = main.main(["snapshot", "--include-env", "-o", str(path)])
            self.assertEqual(status, 2)
            output = json.loads(path.read_text())
            self.assertEqual(output["stable"]["environment"]["data"]["TOKEN"], "secret")
            self.assertFalse(output["metadata"]["environment_values_redacted"])

    def test_logs_command_dispatches_to_raw_capture_module(self):
        logs = {"status": "ok", "sources": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logs.json"
            with mock.patch("whl_env.log_capture.collect_logs", return_value=logs) as capture:
                status = main.main([
                    "logs", "--boot", "-1", "--since", "today", "--max-bytes", "64",
                    "-o", str(path)])
            self.assertEqual(status, 0)
            capture.assert_called_once_with(boot="-1", since="today", max_bytes=64)
            self.assertEqual(json.loads(path.read_text()), logs)

    def test_output_does_not_follow_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target"
            target.write_text("unchanged")
            output = Path(directory) / "output"
            output.symlink_to(target)
            with self.assertRaises(FileExistsError):
                output_module.write_json({"value": 1}, str(output))
            self.assertTrue(output.is_symlink())
            output_module.write_json({"value": 1}, str(output), force=True)
            self.assertEqual(target.read_text(), "unchanged")
            self.assertFalse(output.is_symlink())
            self.assertEqual(json.loads(output.read_text()), {"value": 1})

    def test_existing_output_is_preserved_unless_force_is_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            path.write_text("preserve")
            with self.assertRaises(FileExistsError):
                output_module.write_json({"value": 1}, str(path))
            self.assertEqual(path.read_text(), "preserve")
            output_module.write_json({"value": 1}, str(path), force=True)
            self.assertEqual(json.loads(path.read_text()), {"value": 1})

    def test_write_failure_is_nonzero(self):
        with mock.patch("whl_env.collector.collect_system_info", return_value=snapshot()), \
                contextlib.redirect_stderr(io.StringIO()):
            status = main.main(["snapshot", "-o", "/nonexistent-whl-env-dir/out.json"])
        self.assertEqual(status, 3)

    def test_bundle_contains_only_collection_data_and_manifest(self):
        logs = {"status": "ok", "sources": [
            {"source": "journal", "status": "ok", "content": "kernel: can0 bus-off"},
            {"source": "kernel", "status": "ok", "content": ""}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "snapshot").write_text(json.dumps(snapshot()))
            (root / "logs").write_text(json.dumps(logs))
            bundle = root / "bundle.zip"
            self.assertEqual(main.main([
                "bundle", str(root / "snapshot"), str(root / "logs"), "-o", str(bundle)]), 0)
            self.assertEqual(stat.S_IMODE(bundle.stat().st_mode), 0o600)
            with zipfile.ZipFile(bundle) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                capture = json.loads(archive.read("capture.json"))
                self.assertEqual(capture["capture_schema_version"], "1.0")
                self.assertEqual(capture["status"], "partial")
                self.assertIn("stable.devices.data.v4l2",
                              capture["snapshot"]["incomplete_probes"])
                self.assertEqual(capture["logs"]["status"], "ok")
                self.assertIn("no comparison, diagnosis",
                              capture["notice"])
                self.assertEqual(
                    archive.read("logs.json"),
                    json.dumps(logs, ensure_ascii=False, indent=2, sort_keys=True).encode()
                    + b"\n")
                self.assertNotIn("comparison.json", manifest["files"])
                self.assertNotIn("diagnosis.json", manifest["files"])
                for name, metadata in manifest["files"].items():
                    content = archive.read(name)
                    self.assertEqual(metadata["sha256"], hashlib.sha256(content).hexdigest())
                    self.assertEqual(metadata["size_bytes"], len(content))
            original = bundle.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()):
                status = main.main([
                    "bundle", str(root / "snapshot"), str(root / "logs"), "-o", str(bundle)])
            self.assertEqual(status, 3)
            self.assertEqual(bundle.read_bytes(), original)
            self.assertEqual(main.main([
                "bundle", str(root / "snapshot"), str(root / "logs"),
                "-o", str(bundle), "--force"]), 0)

    def test_bundle_rejects_invalid_log_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "bundle.zip"
            with self.assertRaises(ValueError):
                report.write_bundle(snapshot(), {"status": "ok"}, str(destination))
            self.assertFalse(destination.exists())

    def test_bundle_is_partial_when_any_log_source_failed(self):
        logs = {"status": "ok", "sources": [
            {"source": "journal", "status": "error", "content": ""},
            {"source": "kernel", "status": "ok", "content": ""}]}
        capture = report.build_capture_report(snapshot(), logs)
        self.assertEqual(capture["status"], "partial")

    def test_bundle_is_partial_when_log_source_was_skipped_for_limit(self):
        logs = {"status": "ok", "sources": [
            {"source": "journal", "status": "skipped",
             "error": "Capture limit reached.", "content": ""},
            {"source": "kernel", "status": "ok", "content": ""}]}
        capture = report.build_capture_report(snapshot(), logs)
        self.assertEqual(capture["status"], "partial")

    def test_probe_error_without_data_is_incomplete(self):
        self.assertEqual(report.incomplete_probes({
            "cpu": {"status": "error", "error": "failed", "source": "test"}}), ["cpu"])
        self.assertEqual(report.incomplete_probes({
            "cpu": {"status": "ok", "source": "test"}}), ["cpu"])

    def test_dynamic_probe_failure_makes_snapshot_partial(self):
        data = snapshot()
        data["stable"].pop("devices")
        data["dynamic"] = {"memory": {"status": "error", "error": "unavailable"}}
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("whl_env.collector.collect_system_info", return_value=data), \
                    contextlib.redirect_stderr(io.StringIO()) as errors:
                status = main.main(["-o", str(Path(directory) / "snapshot.json")])
        self.assertEqual(status, 2)
        self.assertIn("dynamic.memory", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
