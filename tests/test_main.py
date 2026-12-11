import contextlib
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from whl_env import main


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
    def test_snapshot_redacts_and_reports_nested_incomplete_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            with mock.patch("whl_env.collector.collect_system_info", return_value=snapshot()), \
                    contextlib.redirect_stderr(io.StringIO()) as errors:
                status = main.main(["-o", str(path), "--redact-env"])
            self.assertEqual(status, 2)
            self.assertIn("stable.devices.data.v4l2", errors.getvalue())
            output = json.loads(path.read_text())
            self.assertEqual(output["stable"]["environment"]["data"]["TOKEN"], "[REDACTED]")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_output_does_not_follow_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target"
            target.write_text("unchanged")
            output = Path(directory) / "output"
            output.symlink_to(target)
            main._write_json({"value": 1}, str(output))
            self.assertEqual(target.read_text(), "unchanged")
            self.assertFalse(output.is_symlink())
            self.assertEqual(json.loads(output.read_text()), {"value": 1})

    def test_write_failure_is_nonzero(self):
        with mock.patch("whl_env.collector.collect_system_info", return_value=snapshot()), \
                contextlib.redirect_stderr(io.StringIO()):
            status = main.main(["snapshot", "-o", "/nonexistent-whl-env-dir/out.json"])
        self.assertEqual(status, 3)

    def test_compare_exit_and_required_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = snapshot()
            old["stable"].pop("devices")
            new = json.loads(json.dumps(old))
            new["stable"]["cpu"]["data"]["logical_cores"] = 2
            for name, value in (("old", old), ("new", new), ("baseline", {
                    "schema_version": "1.0", "rules": [{
                        "id": "cores", "path": "stable.cpu.data.logical_cores",
                        "op": "min", "value": 4}]})):
                (root / name).write_text(json.dumps(value))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["compare", str(root / "old"), str(root / "new")]), 1)
                self.assertEqual(main.main(["check", str(root / "new"), str(root / "baseline")]), 1)

    def test_log_analysis_and_bundle_manifest(self):
        logs = {"status": "ok", "sources": [
            {"source": "journal", "status": "ok", "content": "kernel: can0 bus-off"},
            {"source": "kernel", "status": "ok", "content": ""}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "snapshot").write_text(json.dumps(snapshot()))
            (root / "logs").write_text(json.dumps(logs))
            (root / "baseline").write_text(json.dumps({
                "schema_version": "1.0", "rules": [{
                    "id": "cores", "path": "stable.cpu.data.logical_cores",
                    "op": "min", "value": 4}]}))
            bundle = root / "bundle.zip"
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main.main(["diagnose", str(root / "logs")]), 1)
            self.assertEqual(json.loads(output.getvalue())["findings"][0]["kind"], "can_bus_off")
            self.assertEqual(main.main([
                "bundle", str(root / "snapshot"), str(root / "logs"),
                "--baseline", str(root / "baseline"), "-o", str(bundle)]), 0)
            self.assertEqual(stat.S_IMODE(bundle.stat().st_mode), 0o600)
            with zipfile.ZipFile(bundle) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(json.loads(archive.read("check.json"))["overall"], "pass")
                self.assertIn("baseline.json", manifest["files"])
                for name, metadata in manifest["files"].items():
                    content = archive.read(name)
                    self.assertEqual(metadata["sha256"], hashlib.sha256(content).hexdigest())
                    self.assertEqual(metadata["size_bytes"], len(content))

    def test_invalid_logs_not_reported_healthy(self):
        with self.assertRaises(ValueError):
            main._diagnose({"status": "ok"})
        with self.assertRaises(ValueError):
            main._diagnose({"sources": []})

    def test_requested_boot_time_check_is_unknown_without_timing(self):
        logs = {"status": "ok", "sources": [
            {"source": "journal", "status": "ok", "content": "booted"},
            {"source": "kernel", "status": "ok", "content": "booted"}]}
        result = main._diagnose(logs, boot_warn_seconds=30)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["boot_time_check"]["status"], "unknown")

    def test_probe_error_without_data_is_incomplete(self):
        self.assertEqual(main._incomplete_probes({
            "cpu": {"status": "error", "error": "failed", "source": "test"}}), ["cpu"])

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
