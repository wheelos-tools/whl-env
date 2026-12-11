import contextlib
import io
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest import mock


SENSOR = Path(__file__).resolve().parents[1] / "whl_env/hardware/sensors/sensor.py"


class SensorExampleSafetyTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self.addCleanup(self.sandbox.cleanup)
        with mock.patch.dict("sys.modules", {"numpy": None, "cv2": None}):
            self.sensor = runpy.run_path(str(SENSOR), run_name="sensor_safety_fixture")

    def test_example_uses_only_temporary_devices_and_cleans_up(self):
        original_exists = os.path.exists
        original_unlink = os.unlink
        checked = []
        removed = []

        def guarded_exists(path):
            path = os.fsdecode(path)
            self.assertFalse(path == "/dev" or path.startswith("/dev/"), path)
            if os.path.dirname(path).startswith(self.sandbox.name):
                checked.append(path)
            return original_exists(path)

        def guarded_unlink(path, *args, **kwargs):
            path = os.fsdecode(path)
            self.assertFalse(path == "/dev" or path.startswith("/dev/"), path)
            removed.append(path)
            return original_unlink(path, *args, **kwargs)

        with mock.patch.dict("sys.modules", {"numpy": None, "cv2": None}), \
                mock.patch.dict(os.environ, {"TMPDIR": self.sandbox.name}), \
                mock.patch("os.path.exists", side_effect=guarded_exists), \
                mock.patch("os.unlink", side_effect=guarded_unlink), \
                mock.patch("time.sleep"), contextlib.redirect_stdout(io.StringIO()) as output:
            runpy.run_path(str(SENSOR), run_name="__main__")

        self.assertEqual({os.path.basename(p) for p in checked}, {"lidar", "camera", "gps"})
        self.assertEqual(set(removed), set(checked))
        self.assertEqual(os.listdir(self.sandbox.name), [])
        self.assertIn("SYSTEM HEALTH:", output.getvalue())

    def test_cleanup_after_example_failure(self):
        with mock.patch.dict(os.environ, {"TMPDIR": self.sandbox.name}):
            with self.assertRaisesRegex(RuntimeError, "example failed"):
                with self.sensor["_example_devices"]() as directory:
                    self.assertEqual(set(os.listdir(directory)), {"lidar", "camera", "gps"})
                    raise RuntimeError("example failed")
        self.assertEqual(os.listdir(self.sandbox.name), [])

    def test_existing_file_is_not_removed(self):
        directory = os.path.join(self.sandbox.name, "existing")
        os.mkdir(directory)
        camera = os.path.join(directory, "camera")
        with open(camera, "w") as existing:
            existing.write("preserve")

        with mock.patch.dict(os.environ, {"TMPDIR": self.sandbox.name}), \
                mock.patch("tempfile.mkdtemp", return_value=directory), \
                self.assertLogs(level="WARNING"):
            with self.assertRaises(FileExistsError):
                with self.sensor["_example_devices"]():
                    self.fail("creation should fail")

        self.assertEqual(os.listdir(directory), ["camera"])
        with open(camera) as existing:
            self.assertEqual(existing.read(), "preserve")

    def test_dev_temporary_root_is_rejected(self):
        alias = os.path.join(self.sandbox.name, "dev-alias")
        os.symlink("/dev", alias)
        for root in ("/dev", alias):
            with self.subTest(root=root), \
                    mock.patch.dict(os.environ, {"TMPDIR": root}), \
                    mock.patch("tempfile.gettempdir", side_effect=AssertionError("unsafe probe")), \
                    mock.patch("tempfile.mkdtemp") as create:
                with self.assertRaises(RuntimeError):
                    with self.sensor["_example_devices"]():
                        self.fail("unsafe root should be rejected")
                create.assert_not_called()

    def test_device_file_check_still_accepts_real_configured_paths(self):
        path = os.path.join(self.sandbox.name, "configured")
        with open(path, "w"):
            pass
        executor = self.sensor["CheckExecutor"]
        statuses = self.sensor["HealthStatus"]
        self.assertEqual(executor.device_file(path).status, statuses.HEALTHY)
        self.assertEqual(executor.device_file(path + "-missing").status, statuses.CRITICAL)


if __name__ == "__main__":
    unittest.main()
