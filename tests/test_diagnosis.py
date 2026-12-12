import json
import subprocess
import sys
import unittest
from unittest import mock

from whl_env import diagnosis, log_capture


def result(status="ok", content="", error=None, stderr="", truncated=False):
    return {"status": status, "content": content, "error": error, "stderr": stderr,
            "truncated": truncated,
            "bytes_captured": len(content.encode()) + len(stderr.encode())}


class CollectLogsTests(unittest.TestCase):
    def test_scoped_commands_and_serializable_result(self):
        with mock.patch.object(log_capture, "_run_command",
                               side_effect=lambda *args: result()) as run:
            logs = log_capture.collect_logs(boot="-1", since="2025-01-01 12:00:00")
        commands = [call[0][0] for call in run.call_args_list]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertEqual(command[0], "journalctl")
            self.assertIn("--boot=-1", command)
            self.assertIn("--since=2025-01-01 12:00:00", command)
        self.assertIn("--kernel", commands[1])
        self.assertEqual([s["source"] for s in logs["sources"]],
                         ["journal", "kernel", "boot_time", "critical_chain"])
        self.assertEqual([s["status"] for s in logs["sources"]],
                         ["ok", "ok", "skipped", "skipped"])
        json.dumps(logs)

    def test_complete_boot_ids_do_not_use_current_boot_data(self):
        for boot in ("0123456789abcdef0123456789abcdef",
                     "01234567-89ab-cdef-0123-456789abcdef"):
            with self.subTest(boot=boot), mock.patch(
                    "builtins.open", mock.mock_open(
                        read_data="11111111-2222-3333-4444-555555555555\n")), \
                    mock.patch.object(log_capture, "_run_command",
                                      side_effect=lambda *args: result()) as run:
                log_capture.collect_logs(boot=boot)
                self.assertEqual(run.call_count, 2)
                for call in run.call_args_list:
                    self.assertIn("--boot=" + boot, call[0][0])
                    self.assertFalse(any(arg.startswith("--since=") for arg in call[0][0]))
                self.assertIn("--kernel", run.call_args_list[1][0][0])

    def test_current_boot_id_uses_current_boot_sources(self):
        boot = "0123456789ABCDEF0123456789ABCDEF"
        with mock.patch("builtins.open", mock.mock_open(
                read_data="01234567-89ab-cdef-0123-456789abcdef\n")), \
                mock.patch.object(log_capture, "_run_command",
                                  side_effect=lambda *args: result()) as run:
            logs = log_capture.collect_logs(boot=boot)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(run.call_args_list[1][0][0], ["dmesg", "--time-format=iso"])
        self.assertEqual(run.call_args_list[3][0][0], ["systemd-analyze", "critical-chain"])
        self.assertEqual(logs["sources"][3]["status"], "ok")

    def test_unavailable_boot_id_is_conservatively_treated_as_historical(self):
        with mock.patch("builtins.open", side_effect=OSError("unavailable")), \
                mock.patch.object(log_capture, "_run_command",
                                  side_effect=lambda *args: result()) as run:
            logs = log_capture.collect_logs(boot="0123456789abcdef0123456789abcdef")
        self.assertEqual(run.call_count, 2)
        self.assertIn("--kernel", run.call_args_list[1][0][0])
        self.assertEqual(logs["sources"][3]["status"], "skipped")

    def test_current_boot_commands_use_since_only_for_logs(self):
        with mock.patch.object(log_capture, "_run_command",
                               side_effect=lambda *args: result()) as run:
            log_capture.collect_logs(boot="+0", since="today")
        commands = [call[0][0] for call in run.call_args_list]
        self.assertIn("--since=today", commands[0])
        self.assertIn("--since=today", commands[1])
        self.assertEqual(commands[2], ["systemd-analyze", "time"])
        self.assertEqual(commands[3], ["systemd-analyze", "critical-chain"])

    def test_historical_kernel_failure_and_evidence(self):
        responses = [
            result(),
            result("error", content="can0: bus-off", error="Command exited with status 1.",
                   stderr="No such boot ID"),
        ]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses):
            logs = log_capture.collect_logs(boot="-2")
        self.assertEqual(logs["status"], "partial")
        self.assertEqual(logs["sources"][1]["status"], "error")
        self.assertIn("No such boot", logs["sources"][1]["stderr"])
        self.assertEqual(logs["sources"][2]["status"], "skipped")
        self.assertEqual(logs["sources"][3]["status"], "skipped")
        findings = diagnosis.diagnose_logs(logs)
        self.assertEqual(findings[0]["source"], "kernel")
        self.assertEqual(findings[0]["evidence"], "can0: bus-off")

    def test_critical_chain_timeout_is_partial(self):
        responses = [result(), result(), result(),
                     result("timeout", error="Command timed out after 5 seconds.")]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses) as run:
            logs = log_capture.collect_logs()
        self.assertEqual(run.call_count, 4)
        self.assertEqual(logs["sources"][3]["source"], "critical_chain")
        self.assertEqual(logs["sources"][3]["status"], "timeout")
        self.assertEqual(logs["status"], "partial")
        self.assertFalse(logs["truncated"])

    def test_critical_chain_uses_remaining_shared_byte_limit(self):
        responses = [
            result(content="a"),
            result(content="bc"),
            result(content="de"),
            result("truncated", content="fgh", truncated=True),
        ]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses) as run:
            logs = log_capture.collect_logs(max_bytes=8)
        self.assertEqual([call[0][1] for call in run.call_args_list], [2, 3, 3, 3])
        self.assertEqual([s["limit_bytes"] for s in logs["sources"]], [2, 3, 3, 3])
        self.assertEqual(logs["bytes_captured"], 8)
        self.assertTrue(logs["truncated"])
        self.assertEqual(logs["status"], "partial")
        self.assertEqual(logs["sources"][3]["content"], "fgh")

    def test_critical_chain_is_skipped_when_budget_is_exhausted(self):
        responses = [result(content="a"), result(content="b")]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses) as run:
            logs = log_capture.collect_logs(max_bytes=2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(logs["sources"][3]["status"], "skipped")
        self.assertEqual(logs["sources"][3]["error"], "Capture limit reached.")
        self.assertEqual(logs["sources"][3]["limit_bytes"], 0)
        self.assertTrue(logs["truncated"])
        self.assertEqual(logs["status"], "partial")

    def test_invalid_inputs_never_run_a_command(self):
        invalid = [
            {"boot": "--all"}, {"boot": "0;id"}, {"boot": "abc"},
            {"boot": "0123456789abcdef"}, {"boot": 0}, {"boot": "0\n"},
            {"since": "--all"}, {"since": "  -x"}, {"since": "today\n--all"},
            {"since": ""}, {"since": 42}, {"max_bytes": 0},
            {"max_bytes": True}, {"max_bytes": log_capture._MAX_BYTES + 1},
        ]
        with mock.patch.object(log_capture, "_run_command") as run:
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(ValueError):
                    log_capture.collect_logs(**args)
            run.assert_not_called()

    def test_failures_are_distinguished_from_empty_logs(self):
        responses = [
            result("error", error="Command exited with status 1.",
                   stderr="No such boot ID"),
            result("error", error="Command exited with status 1.",
                   stderr="Operation not permitted"),
            result("unavailable", error="Command not found: systemd-analyze."),
            result("unavailable", error="Command not found: systemd-analyze."),
        ]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses):
            logs = log_capture.collect_logs()
        self.assertEqual(logs["status"], "partial")
        self.assertEqual([s["status"] for s in logs["sources"]],
                         ["error", "error", "unavailable", "unavailable"])
        self.assertIn("No such boot", logs["sources"][0]["stderr"])
        self.assertIn("not permitted", logs["sources"][1]["stderr"])
        self.assertEqual(diagnosis.diagnose_logs(logs), [])

    def test_journal_success_with_permission_hint_is_partial(self):
        warning = ("Hint: You are currently not seeing messages from other users "
                   "and the system.\nUsers in groups 'adm', 'systemd-journal' can see all messages.\n")
        content = "kernel: can0: bus-off\n"
        responses = [result(content=content, stderr=warning),
                     result(), result(), result()]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses):
            logs = log_capture.collect_logs()
        journal = logs["sources"][0]
        self.assertEqual(journal["status"], "partial")
        self.assertTrue(journal["permission_limited"])
        self.assertEqual(journal["content"], content)
        self.assertEqual(journal["stderr"], warning)
        self.assertIsNone(journal["error"])
        self.assertEqual(logs["status"], "partial")
        self.assertFalse(logs["truncated"])
        finding = diagnosis.diagnose_logs(logs)[0]
        self.assertEqual(finding["source"], "journal")
        self.assertEqual(finding["evidence"], content.rstrip())
        self.assertTrue(finding["permission_limited"])
        json.dumps(logs)

    def test_empty_journal_with_permission_hint_is_not_a_healthy_result(self):
        warning = "Hint: You are currently not seeing messages from other users and the system."
        with mock.patch.object(log_capture, "_run_command",
                               side_effect=[result(stderr=warning), result()]):
            logs = log_capture.collect_logs(boot="-1")
        self.assertEqual(logs["status"], "partial")
        self.assertEqual(logs["sources"][0]["status"], "partial")
        self.assertEqual(diagnosis.diagnose_logs(logs), [])

    def test_historical_kernel_permission_hint_is_partial(self):
        warning = "NOT SEEING MESSAGES FROM OTHER USERS AND THE SYSTEM"
        with mock.patch.object(log_capture, "_run_command",
                               side_effect=[result(), result(stderr=warning)]):
            logs = log_capture.collect_logs(boot="-1")
        self.assertEqual(logs["sources"][0]["status"], "ok")
        self.assertEqual(logs["sources"][1]["status"], "partial")
        self.assertTrue(logs["sources"][1]["permission_limited"])
        self.assertEqual(logs["status"], "partial")

    def test_kernel_permission_diagnostics_with_success_exit(self):
        for warning in ("Operation not permitted", "Permission denied",
                        "Insufficient permissions"):
            with self.subTest(warning=warning), mock.patch.object(
                    log_capture, "_run_command",
                    side_effect=[result(), result(stderr=warning), result(), result()]):
                logs = log_capture.collect_logs()
                self.assertEqual(logs["sources"][1]["status"], "partial")
                self.assertTrue(logs["sources"][1]["permission_limited"])
                self.assertEqual(logs["status"], "partial")

    def test_permission_warnings_keep_prior_failure_and_truncation(self):
        for status in ("error", "timeout", "truncated"):
            with self.subTest(status=status), mock.patch.object(
                    log_capture, "_run_command",
                    side_effect=[result(status, content="error from kernel",
                                        error="command did not finish",
                                        stderr="Permission denied",
                                        truncated=status == "truncated"),
                                 result()]):
                logs = log_capture.collect_logs(boot="-1")
                source = logs["sources"][0]
                self.assertEqual(source["status"], status)
                self.assertTrue(source["permission_limited"])
                self.assertEqual(source["error"], "command did not finish")
                self.assertEqual(source["truncated"], status == "truncated")
                self.assertEqual(logs["status"], "partial")
                self.assertTrue(diagnosis.diagnose_logs(logs)[0]["permission_limited"])

    def test_unrelated_stderr_and_warning_in_log_content_do_not_mark_partial(self):
        warning = "not seeing messages from other users and the system"
        with mock.patch.object(
                log_capture, "_run_command",
                side_effect=[result(content=warning, stderr="Notice: using local journal."),
                             result()]):
            logs = log_capture.collect_logs(boot="-1")
        self.assertEqual(logs["status"], "ok")
        self.assertEqual(logs["sources"][0]["status"], "ok")
        self.assertFalse(logs["sources"][0]["permission_limited"])

    def test_permission_hint_from_successful_subprocess(self):
        popen = subprocess.Popen
        warning = "Hint: You are currently not seeing messages from other users and the system."

        def launch(command, **kwargs):
            self.assertEqual(kwargs["env"]["LC_ALL"], "C")
            self.assertFalse(kwargs["shell"])
            script = ("import sys; sys.stdout.write('log line'); "
                      "sys.stderr.write({!r})".format(warning)) if "--kernel" not in command \
                else "pass"
            return popen([sys.executable, "-c", script], **kwargs)

        with mock.patch.object(log_capture.subprocess, "Popen", side_effect=launch):
            logs = log_capture.collect_logs(boot="-1")
        self.assertEqual(logs["sources"][0]["status"], "partial")
        self.assertEqual(logs["sources"][0]["content"], "log line")
        self.assertEqual(logs["sources"][0]["stderr"], warning)
        self.assertEqual(logs["sources"][1]["status"], "ok")
        self.assertEqual(logs["status"], "partial")

    def test_small_limits_are_shared_and_uncovered_sources_are_skipped(self):
        def capture(_, limit):
            return result("truncated", content="x" * limit, truncated=True)

        for limit in (1, 2, 3, 4, 5):
            with self.subTest(limit=limit), mock.patch.object(
                    log_capture, "_run_command", side_effect=capture) as run:
                logs = log_capture.collect_logs(max_bytes=limit)
                self.assertEqual(run.call_count, min(limit, 4))
                self.assertEqual(logs["bytes_captured"], limit)
                self.assertTrue(logs["truncated"])
                self.assertEqual(logs["status"], "partial")
                for source in logs["sources"]:
                    if source["status"] == "skipped":
                        self.assertEqual(source["error"], "Capture limit reached.")
                        self.assertEqual(source["limit_bytes"], 0)
                    else:
                        self.assertEqual(source["status"], "truncated")
                        self.assertLessEqual(source["bytes_captured"], source["limit_bytes"])

    def test_historical_quota_only_counts_applicable_sources(self):
        def capture(_, limit):
            return result("truncated", content="x" * limit, truncated=True)

        with mock.patch.object(log_capture, "_run_command", side_effect=capture) as run:
            logs = log_capture.collect_logs(boot="-1", max_bytes=20)
        self.assertEqual([call[0][1] for call in run.call_args_list], [10, 10])
        self.assertEqual([s["limit_bytes"] for s in logs["sources"]], [10, 10, 0, 0])
        self.assertEqual(logs["bytes_captured"], 20)
        self.assertEqual(logs["status"], "partial")

    def test_unused_shares_are_available_to_later_sources(self):
        responses = [result("truncated", content="x" * 100, truncated=True),
                     result(content="can"), result(content="time"), result(content="chain")]
        with mock.patch.object(log_capture, "_run_command", side_effect=responses) as run:
            logs = log_capture.collect_logs(max_bytes=400)
        self.assertEqual([call[0][1] for call in run.call_args_list], [100, 100, 149, 293])
        self.assertEqual(logs["bytes_captured"], 112)
        self.assertEqual(logs["status"], "partial")

    def test_large_journal_still_allows_other_real_bounded_captures(self):
        popen = subprocess.Popen
        text = {
            "journalctl": "j" * 10000,
            "dmesg": "can0: bus-off\n",
            "time": "Startup finished in 1s (kernel) = 5s\n",
            "critical-chain": "example.service @4s +1s\n",
        }

        def launch(command, **kwargs):
            key = command[1] if command[0] == "systemd-analyze" else command[0]
            script = "import sys; sys.stdout.write({!r})".format(text[key])
            return popen([sys.executable, "-c", script], **kwargs)

        with mock.patch.object(log_capture.subprocess, "Popen", side_effect=launch):
            logs = log_capture.collect_logs(max_bytes=400)
        sources = logs["sources"]
        self.assertEqual([s["status"] for s in sources], ["truncated", "ok", "ok", "ok"])
        self.assertTrue(logs["truncated"])
        self.assertEqual(logs["status"], "partial")
        self.assertLessEqual(logs["bytes_captured"], logs["max_bytes"])
        self.assertEqual(logs["bytes_captured"], sum(s["bytes_captured"] for s in sources))
        for source in sources:
            self.assertLessEqual(source["bytes_captured"], source["limit_bytes"])
        kinds = {finding["kind"] for finding in diagnosis.diagnose_logs(logs, 2)}
        self.assertIn("can_bus_off", kinds)
        self.assertIn("slow_boot", kinds)


class CommandTests(unittest.TestCase):
    def test_missing_command(self):
        with mock.patch.object(log_capture.subprocess, "Popen", side_effect=FileNotFoundError):
            output = log_capture._run_command(["journalctl"], 100)
        self.assertEqual(output["status"], "unavailable")
        self.assertIsNotNone(output["error"])

    def test_exit_failure_captures_error_and_uses_restricted_subprocess(self):
        popen = subprocess.Popen
        with mock.patch.object(log_capture.subprocess, "Popen", wraps=popen) as called:
            output = log_capture._run_command(
                [sys.executable, "-c", "import sys; sys.stderr.write('permission denied'); sys.exit(2)"],
                100)
        self.assertEqual(output["status"], "error")
        self.assertIn("status 2", output["error"])
        self.assertEqual(output["stderr"], "permission denied")
        self.assertFalse(called.call_args[1]["shell"])
        self.assertEqual(called.call_args[1]["stdin"], subprocess.DEVNULL)
        self.assertNotIn("LD_PRELOAD", called.call_args[1]["env"])

    def test_timeout_is_not_reported_as_empty_success(self):
        popen = subprocess.Popen
        with mock.patch.object(log_capture.subprocess, "Popen", wraps=popen):
            output = log_capture._run_command(
                [sys.executable, "-c", "import time; time.sleep(2)"], 100, timeout=0.1)
        self.assertEqual(output["status"], "timeout")
        self.assertIn("timed out", output["error"])

    def test_output_is_bounded_even_when_command_writes_more(self):
        popen = subprocess.Popen
        with mock.patch.object(log_capture.subprocess, "Popen", wraps=popen):
            output = log_capture._run_command(
                [sys.executable, "-c", "import sys; sys.stdout.write('x' * 1000000)"], 32)
        self.assertTrue(output["truncated"])
        self.assertEqual(output["status"], "truncated")
        self.assertEqual(output["bytes_captured"], 32)
        self.assertEqual(output["content"], "x" * 32)

    def test_exact_limit_is_not_truncated(self):
        output = log_capture._run_command(
            [sys.executable, "-c", "import sys; sys.stdout.write('abc')"], 3)
        self.assertEqual(output["status"], "ok")
        self.assertFalse(output["truncated"])

    def test_stderr_also_counts_toward_capture_limit(self):
        output = log_capture._run_command(
            [sys.executable, "-c",
             "import sys; sys.stderr.write('x' * 1000000)"], 16)
        self.assertTrue(output["truncated"])
        self.assertEqual(output["bytes_captured"], 16)
        self.assertEqual(output["stderr"], "x" * 16)


class DiagnoseTests(unittest.TestCase):
    def test_evidence_and_source_for_each_rule(self):
        lines = ("kernel: CAN can0: bus-off\n"
                 "systemd: Failed to start example.service\n"
                 "kernel: failed to load driver example\n"
                 "kernel: error reading device\n"
                 "unrelated normal message")
        logs = {"sources": [{"source": "journal", "content": lines},
                            {"source": "kernel", "content": "can1: bus off"}]}
        findings = diagnosis.diagnose_logs(logs)
        self.assertEqual({f["kind"] for f in findings},
                         {"can_bus_off", "service_failure", "device_load_failure", "error"})
        for finding in findings:
            self.assertIn(finding["evidence"], lines if finding["source"] == "journal"
                          else "can1: bus off")
            self.assertIn("Possible", finding["message"])
        self.assertTrue(any(f["source"] == "kernel" for f in findings))

    def test_unavailable_and_empty_logs_do_not_claim_health(self):
        logs = {"sources": [{"source": "journal", "status": "error", "content": "",
                             "error": "permission denied"},
                            {"source": "kernel", "status": "unavailable", "content": ""}]}
        self.assertEqual(diagnosis.diagnose_logs(logs), [])
        self.assertEqual(diagnosis.diagnose_logs({"sources": []}), [])

    def test_deduplicates_and_limits_evidence(self):
        line = "error " + "x" * 1000
        findings = diagnosis.diagnose_logs(
            {"sources": [{"source": "journal", "content": line + "\n" + line}]})
        self.assertEqual(len(findings), 1)
        self.assertEqual(len(findings[0]["evidence"]), 512)

    def test_slow_boot_duration_units_and_original_evidence(self):
        examples = [
            ("500ms", 0.5),
            ("1.25s", 1.25),
            ("2min", 120.0),
            ("1h", 3600.0),
            ("1h 2min 3.5s 45ms", 3723.545),
            ("2min 10.321s", 130.321),
            ("1s500ms", 1.5),
        ]
        for duration, seconds in examples:
            line = "Startup finished in 2s (kernel) + 1s (userspace) = " + duration
            logs = {"sources": [{"source": "boot_time", "status": "ok",
                                 "content": line + "\ngraphical.target reached"}]}
            with self.subTest(duration=duration):
                findings = diagnosis.diagnose_logs(logs, boot_warn_seconds=0.1)
                self.assertEqual(len(findings), 1)
                finding = findings[0]
                self.assertEqual(finding["kind"], "slow_boot")
                self.assertEqual(finding["source"], "boot_time")
                self.assertEqual(finding["evidence"], line)
                self.assertEqual(finding["threshold_seconds"], 0.1)
                self.assertAlmostEqual(finding["actual_seconds"], seconds)
                self.assertIn("Possible", finding["message"])
                json.dumps(findings)

    def test_no_threshold_or_non_exceeding_threshold_has_no_boot_finding(self):
        logs = {"sources": [
            {"source": "boot_time", "status": "ok",
             "content": "Startup finished in 1s (kernel) = 0.1s 200ms"},
            {"source": "kernel", "content": "can0: bus-off"},
        ]}
        for args in ((), (None,), (0.3,), (1,)):
            with self.subTest(args=args):
                findings = diagnosis.diagnose_logs(logs, *args)
                self.assertEqual([item["kind"] for item in findings], ["can_bus_off"])

    def test_invalid_boot_thresholds_raise(self):
        for threshold in (0, -1, True, False, "3", float("inf"),
                          float("-inf"), float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                diagnosis.diagnose_logs({"sources": []}, threshold)

    def test_unparseable_startup_lines_are_not_a_pass_or_finding(self):
        lines = [
            "", "Startup finished in 1s", "Startup finished in 1s = ",
            "Startup finished in 1s = 1", "Startup finished in 1s = 1day",
            "Startup finished in 1s = 2s trailing", "Startup finished in 1s = -2s",
            "Startup finished in 1s = 1s 2s", "Startup finished in 1s = 1.2",
            "other Startup finished in 1s = 10s",
            "Startup finished in 1s = " + "9" * 400 + "s",
        ]
        for line in lines:
            with self.subTest(line=line):
                logs = {"sources": [{"source": "boot_time", "status": "ok",
                                     "content": line}]}
                self.assertEqual(diagnosis.diagnose_logs(logs, 0.1), [])

    def test_missing_or_unavailable_boot_time_is_not_a_pass(self):
        line = "Startup finished in 1s = 10s"
        sources = [
            [], [{"source": "journal", "content": line}],
            [{"source": "critical_chain", "content": line}],
            [{"source": "boot_time", "status": "error", "content": line}],
            [{"source": "boot_time", "status": "unavailable", "content": line}],
            [{"source": "boot_time", "status": "timeout", "content": line}],
            [{"source": "boot_time", "status": "skipped", "content": line}],
            [{"source": "boot_time", "status": "truncated", "content": line}],
            [{"source": "boot_time", "status": "ok", "truncated": True, "content": line}],
        ]
        for entries in sources:
            with self.subTest(sources=entries):
                self.assertEqual(diagnosis.diagnose_logs({"sources": entries}, 1), [])

    def test_boot_finding_is_preserved_with_many_log_findings(self):
        logs = {"sources": [
            {"source": "journal", "content": "\n".join("error {}".format(i)
                                                        for i in range(120))},
            {"source": "boot_time", "status": "ok",
             "content": "Startup finished in 10s = 10s"},
        ]}
        findings = diagnosis.diagnose_logs(logs, 1)
        self.assertEqual(len(findings), 100)
        self.assertEqual(findings[0]["kind"], "slow_boot")


if __name__ == "__main__":
    unittest.main()
