"""Synthetic snapshot tests; no collectors, hardware, or host expectations."""

import copy
import unittest

from whl_env.baseline import check_snapshot, compare_snapshots


def snapshot(data=None):
    return {
        "schema_version": "1.0",
        "metadata": {"host": "synthetic"},
        "stable": {"cpu": {
            "status": "ok",
            "data": {"logical_cores": 8, "model": "test"} if data is None else data,
        }},
        "dynamic": {"load": 1},
    }


def baseline(op="eq", value=8, path="stable.cpu.data.logical_cores",
             required=True):
    return {"schema_version": "1.0", "rules": [{
        "id": "cores", "path": path, "op": op,
        "value": value, "required": required,
    }]}


def grouped_snapshot(section, probe, status, data):
    item = snapshot()
    item["stable"] = {section: {
        "status": "ok",
        "data": {probe: {"status": status, "data": data}},
    }}
    return item


class CompareSnapshotsTests(unittest.TestCase):
    def test_equal_ignores_metadata_dynamic_and_dictionary_order(self):
        old = snapshot()
        new = snapshot({"model": "test", "logical_cores": 8})
        new["metadata"] = {"host": "other", "time": 900}
        new["dynamic"] = {"load": 99}
        self.assertEqual(compare_snapshots(old, new), {
            "status": "equal", "equal": True, "differences": []})

    def test_nested_changes_have_paths_and_values(self):
        result = compare_snapshots(snapshot({"nested": {"cores": 8}}),
                                   snapshot({"nested": {"cores": 4}}))
        self.assertEqual(result["status"], "changed")
        self.assertFalse(result["equal"])
        difference = result["differences"][0]
        self.assertEqual(difference["path"], "stable.cpu.data.nested.cores")
        self.assertEqual((difference["old"], difference["new"]), (8, 4))

    def test_stable_identities_ignore_list_order(self):
        for key in ("id", "name", "device", "path", "interface", "node"):
            with self.subTest(key=key):
                items = [{key: "a", "size": 1}, {key: "b", "size": 2}]
                result = compare_snapshots(snapshot(items),
                                           snapshot(list(reversed(items))))
                self.assertEqual(result["status"], "equal")

    def test_grouped_nested_unavailable_and_partial_are_unknown(self):
        for section, probe in (("devices", "socketcan"),
                               ("nvidia_software", "cuda")):
            for status in ("unavailable", "partial"):
                with self.subTest(section=section, status=status):
                    item = grouped_snapshot(section, probe, status, [])
                    good = grouped_snapshot(section, probe, "ok", [])
                    for old, new in ((item, item), (good, item), (item, good)):
                        result = compare_snapshots(old, new)
                        self.assertEqual(result["status"], "unknown")
                        self.assertIsNone(result["equal"])
                        self.assertEqual(
                            result["differences"][0]["path"],
                            "stable.{}.data.{}.status".format(section, probe))

    def test_nested_can_and_node_lists_ignore_order(self):
        for key in ("interface", "node"):
            devices = [{key: "can0"}, {key: "can1"}]
            old = grouped_snapshot("devices", "socketcan", "ok", devices)
            new = grouped_snapshot("devices", "socketcan", "ok", devices[::-1])
            self.assertEqual(compare_snapshots(old, new)["status"], "equal")

    def test_identified_devices_preserve_changes_beside_unknown_probe(self):
        old_devices = [
            {"interface": "vcan0", "bitrate_bps": {
                "status": "unavailable", "data": None}},
            {"interface": "can0", "bitrate_bps": {
                "status": "ok", "data": 500000}},
        ]
        new_devices = copy.deepcopy(old_devices[::-1])
        new_devices[0]["bitrate_bps"]["data"] = 250000
        old = grouped_snapshot("devices", "socketcan", "ok", old_devices)
        new = grouped_snapshot("devices", "socketcan", "ok", new_devices)
        result = compare_snapshots(old, new)
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["equal"])
        self.assertEqual(len(result["differences"]), 2)
        differences = {item["status"]: item for item in result["differences"]}
        prefix = "stable.devices.data.socketcan.data"
        self.assertEqual(differences["unknown"]["path"],
                         prefix + '[interface="vcan0"].bitrate_bps.status')
        self.assertEqual(differences["changed"]["path"],
                         prefix + '[interface="can0"].bitrate_bps.data')
        self.assertEqual((differences["changed"]["old"],
                          differences["changed"]["new"]), (500000, 250000))

    def test_outer_probe_metadata_does_not_change_configuration(self):
        old, new = snapshot(), snapshot()
        old["stable"]["cpu"].update({
            "source": "sysfs", "issues": [], "duration_ms": 1})
        new["stable"]["cpu"].update({
            "source": "fallback", "issues": ["Different evidence source"]})
        self.assertEqual(compare_snapshots(old, new), {
            "status": "equal", "equal": True, "differences": []})

    def test_nested_probe_metadata_is_ignored_in_mappings_and_lists(self):
        before = {"status": "ok", "data": 500000,
                  "source": "sysfs", "issues": []}
        after = {"status": "ok", "data": 500000, "source": {
            "status": "unavailable", "data": None}}
        pairs = [
            ({"bitrate_bps": before}, {"bitrate_bps": after}),
            ([before], [after]),
            ([{"interface": "can0", "bitrate_bps": before}],
             [{"interface": "can0", "bitrate_bps": after}]),
        ]
        for old_data, new_data in pairs:
            with self.subTest(data=old_data):
                result = compare_snapshots(snapshot(old_data), snapshot(new_data))
                self.assertEqual(result["status"], "equal")
                self.assertEqual(result["differences"], [])

    def test_nested_probe_data_changes_ignore_metadata_changes(self):
        before = {"status": "ok", "data": 500000,
                  "source": "sysfs", "issues": []}
        after = {"status": "ok", "data": 250000, "source": "fallback"}
        result = compare_snapshots(snapshot({"bitrate_bps": before}),
                                   snapshot({"bitrate_bps": after}))
        self.assertEqual(result["status"], "changed")
        self.assertEqual(len(result["differences"]), 1)
        difference = result["differences"][0]
        self.assertEqual(difference["path"], "stable.cpu.data.bitrate_bps.data")
        self.assertEqual((difference["old"], difference["new"]), (500000, 250000))

    def test_nested_probe_missing_status_or_data_is_unknown(self):
        good = {"status": "ok", "data": 500000}
        for incomplete in ({"data": 500000}, {"status": "ok"},
                           {"status": "ok", "data": None},
                           {"status": "partial", "data": 500000}):
            for before, after in ((good, incomplete), (incomplete, good),
                                  (incomplete, incomplete)):
                with self.subTest(before=before, after=after):
                    result = compare_snapshots(
                        snapshot({"bitrate_bps": before}),
                        snapshot({"bitrate_bps": after}))
                    self.assertEqual(result["status"], "unknown")
                    self.assertIsNone(result["equal"])

    def test_added_identified_device_retains_unknown_probe_evidence(self):
        old = snapshot([{"interface": "can0", "bitrate_bps": {
            "status": "ok", "data": 500000}}])
        new = copy.deepcopy(old)
        new["stable"]["cpu"]["data"].append({
            "interface": "vcan0", "bitrate_bps": {
                "status": "unavailable", "data": None}})
        result = compare_snapshots(old, new)
        self.assertEqual({item["status"] for item in result["differences"]},
                         {"changed", "unknown"})
        self.assertEqual(result["status"], "unknown")

    def test_nested_probe_inside_unidentified_list_is_unknown(self):
        for status in ("unavailable", "partial"):
            item = snapshot([{"status": status, "data": []}])
            self.assertEqual(compare_snapshots(item, item)["status"], "unknown")

    def test_identity_change_and_membership(self):
        old = snapshot([{"id": "a", "size": 1}, {"id": "b", "size": 2}])
        new = snapshot([{"id": "b", "size": 3}, {"id": "c", "size": 4}])
        differences = compare_snapshots(old, new)["differences"]
        self.assertEqual(len(differences), 3)
        self.assertTrue(all(item["status"] == "changed" for item in differences))
        self.assertIn('stable.cpu.data[id="b"].size',
                      [item["path"] for item in differences])
        self.assertEqual(compare_snapshots(snapshot([]), new)["status"], "changed")
        self.assertEqual(compare_snapshots(old, snapshot([]))["status"], "changed")

    def test_unidentified_and_duplicate_lists_are_conservative(self):
        for items in ([1, 2], [{"id": "same", "x": 1},
                              {"id": "same", "x": 2}]):
            with self.subTest(items=items):
                self.assertEqual(compare_snapshots(
                    snapshot(items), snapshot(list(reversed(items))))["status"],
                    "changed")

    def test_identity_falls_back_to_another_unique_key(self):
        items = [{"id": "same", "name": "a"}, {"id": "same", "name": "b"}]
        self.assertEqual(compare_snapshots(
            snapshot(items), snapshot(list(reversed(items))))["status"], "equal")

    def test_missing_fields_never_equal(self):
        good = snapshot()
        cases = []
        for path in (("stable",), ("stable", "cpu"),
                     ("stable", "cpu", "status"), ("stable", "cpu", "data")):
            missing = copy.deepcopy(good)
            node = missing
            for key in path[:-1]:
                node = node[key]
            del node[path[-1]]
            cases.append(missing)
        cases.extend([snapshot(None), snapshot()])
        cases[-2]["stable"]["cpu"]["data"] = None
        cases[-1]["stable"] = {}
        for missing in cases:
            for old, new in ((good, missing), (missing, good), (missing, missing)):
                with self.subTest(missing=missing):
                    result = compare_snapshots(old, new)
                    self.assertEqual(result["status"], "unknown")
                    self.assertIsNone(result["equal"])
        missing_field = snapshot({"model": "test"})
        for old, new in ((good, missing_field), (missing_field, good)):
            self.assertEqual(compare_snapshots(old, new)["status"], "unknown")

    def test_non_ok_probes_are_unknown_even_when_identical(self):
        for status in ("error", "unavailable", "unsupported",
                       "permission_denied", "invalid", None):
            item = snapshot()
            item["stable"]["cpu"]["status"] = status
            result = compare_snapshots(item, item)
            self.assertEqual(result["status"], "unknown")
            self.assertEqual(result["differences"][0]["path"], "stable.cpu.status")

    def test_schema_incompatibility_and_absence(self):
        for version in ("2.0", None, 1.0):
            item = snapshot()
            item["schema_version"] = version
            self.assertEqual(compare_snapshots(item, item)["status"], "unknown")
            self.assertEqual(compare_snapshots(snapshot(), item)["status"], "unknown")
        item = snapshot()
        del item["schema_version"]
        self.assertEqual(compare_snapshots(item, item)["status"], "unknown")
        self.assertEqual(compare_snapshots(None, snapshot())["status"], "unknown")

    def test_known_change_retained_alongside_unknown(self):
        old = snapshot()
        new = snapshot({"logical_cores": 4})
        result = compare_snapshots(old, new)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual({item["status"] for item in result["differences"]},
                         {"changed", "unknown"})

    def test_json_type_changes_and_invalid_data(self):
        self.assertEqual(compare_snapshots(
            snapshot({"value": True}), snapshot({"value": 1}))["status"], "changed")
        self.assertEqual(compare_snapshots(
            snapshot({"value": 1}), snapshot({"value": 1.0}))["status"], "equal")
        self.assertEqual(compare_snapshots(
            snapshot(float("nan")), snapshot(float("nan")))["status"], "unknown")

    def test_ordinary_null_stable_fields_compare_as_json_values(self):
        for data in ({"item": None}, {"nested": {"item": None}}, [None],
                     [{"interface": "can0", "node": None}]):
            with self.subTest(data=data):
                result = compare_snapshots(snapshot(data), snapshot(data))
                self.assertEqual(result["status"], "equal")
                self.assertTrue(result["equal"])
        for before, after in ((None, "/mnt/data"), ("/mnt/data", None)):
            result = compare_snapshots(snapshot({"mountpoint": before}),
                                       snapshot({"mountpoint": after}))
            self.assertEqual(result["status"], "changed")
            self.assertFalse(result["equal"])
            self.assertEqual(result["differences"][0]["path"],
                             "stable.cpu.data.mountpoint")

    def test_null_probe_data_remains_unknown(self):
        item = snapshot()
        item["stable"]["cpu"]["data"] = None
        self.assertEqual(compare_snapshots(item, item)["status"], "unknown")
        nested = grouped_snapshot("devices", "socketcan", "ok", None)
        result = compare_snapshots(nested, nested)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["differences"][0]["path"],
                         "stable.devices.data.socketcan.data")

    def test_malformed_stable_sections_are_unknown(self):
        for stable in (None, [], {"cpu": []}, {1: {"status": "ok", "data": 1}}):
            item = snapshot()
            item["stable"] = stable
            self.assertEqual(compare_snapshots(item, item)["status"], "unknown")

    def test_inputs_not_mutated(self):
        old, new = snapshot(), snapshot({"logical_cores": 4})
        saved = copy.deepcopy((old, new))
        compare_snapshots(old, new)
        self.assertEqual((old, new), saved)


class CheckSnapshotTests(unittest.TestCase):
    def test_nested_probe_status_blocks_path_and_container_checks(self):
        for section, probe in (("devices", "socketcan"),
                               ("nvidia_software", "cuda")):
            for status in ("unavailable", "partial"):
                for suffix, expected in ((".data", []), (".status", status),
                                         ("", {"status": status, "data": []})):
                    with self.subTest(section=section, status=status,
                                      suffix=suffix):
                        item = grouped_snapshot(section, probe, status, [])
                        path = "stable.{}.data.{}{}".format(section, probe, suffix)
                        result = check_snapshot(item, baseline(
                            "eq", expected, path))
                        self.assertEqual(result["overall"], "unknown")
                        rule = result["results"][0]
                        self.assertEqual(rule["status"], "unknown")
                        self.assertEqual(rule["evidence_path"],
                                         "stable.{}.data.{}.status".format(
                                             section, probe))

    def test_nested_probe_rules_allow_ok_and_skip_optional_unknown(self):
        path = "stable.devices.data.socketcan.data"
        good = grouped_snapshot("devices", "socketcan", "ok", [])
        self.assertEqual(check_snapshot(
            good, baseline("eq", [], path))["overall"], "pass")
        bad = grouped_snapshot("devices", "socketcan", "partial", [])
        self.assertEqual(check_snapshot(
            bad, baseline("eq", [], path, required=False))["overall"], "skipped")
        self.assertEqual(check_snapshot(
            bad, baseline("contains", "socketcan", "stable.devices.data"))[
                "overall"], "unknown")

    def test_healthy_sibling_rule_does_not_depend_on_failed_probe(self):
        item = grouped_snapshot("devices", "socketcan", "unavailable", [])
        item["stable"]["devices"]["data"]["serial"] = {
            "status": "ok", "data": ["tty0"]}
        result = check_snapshot(item, baseline(
            "contains", "tty0", "stable.devices.data.serial.data"))
        self.assertEqual(result["overall"], "pass")

    def test_nested_probe_missing_data_is_unknown(self):
        item = grouped_snapshot("devices", "socketcan", "ok", [])
        del item["stable"]["devices"]["data"]["socketcan"]["data"]
        self.assertEqual(compare_snapshots(item, item)["status"], "unknown")
        self.assertEqual(check_snapshot(item, baseline(
            "eq", {}, "stable.devices.data.socketcan"))["overall"], "unknown")

    def test_numeric_and_equality_operations(self):
        cases = [("eq", 8, "pass"), ("eq", 4, "fail"),
                 ("min", 8, "pass"), ("min", 9, "fail"),
                 ("max", 8, "pass"), ("max", 7, "fail")]
        for op, value, expected_status in cases:
            with self.subTest(op=op, value=value):
                result = check_snapshot(snapshot(), baseline(op, value))
                self.assertEqual(result["overall"], expected_status)
                rule = result["results"][0]
                self.assertEqual(rule["actual"], 8)
                self.assertEqual(rule["expected"], value)
                self.assertEqual(rule["evidence_path"],
                                 "stable.cpu.data.logical_cores")
                self.assertTrue(rule["message"])

    def test_contains_string_list_and_dictionary(self):
        for actual, expected, status in (
                ("gpu-model", "gpu", "pass"), ("gpu", "cpu", "fail"),
                (["a", "b"], "b", "pass"), (["a"], "b", "fail"),
                ({"driver": "x"}, "driver", "pass"),
                ([{"id": "a"}], {"id": "a"}, "pass"),
                ([True], 1, "fail"), (8, 8, "unknown"),
                ("abc", 1, "unknown"), ({"a": 1}, ["a"], "unknown")):
            with self.subTest(actual=actual, expected=expected):
                result = check_snapshot(snapshot({"item": actual}), baseline(
                    "contains", expected, "stable.cpu.data.item"))
                self.assertEqual(result["overall"], status)

    def test_device_contains_subset_matches_extra_fields_and_duplicates(self):
        for probe, expected, device in (
                ("socketcan", {"interface": "can0"},
                 {"interface": "can0", "bitrate": 500000, "driver": None}),
                ("cameras", {"id": "camera-1"},
                 {"id": "camera-1", "node": "/dev/video0", "serial": None})):
            for devices in ([device], [device, copy.deepcopy(device)]):
                with self.subTest(probe=probe, devices=devices):
                    item = grouped_snapshot("devices", probe, "ok", devices)
                    path = "stable.devices.data.{}.data".format(probe)
                    result = check_snapshot(item, baseline(
                        "contains", expected, path))
                    self.assertEqual(result["overall"], "pass")
                    self.assertEqual(result["results"][0]["actual"], devices)
                    self.assertEqual(result["results"][0]["expected"], expected)
                    self.assertEqual(result["results"][0]["evidence_path"], path)

    def test_device_contains_known_absence_fails(self):
        for devices in ([], [{"interface": "can1", "driver": None}],
                        [{"interface": "can1"}, {"interface": "can1"}]):
            item = grouped_snapshot("devices", "socketcan", "ok", devices)
            report = check_snapshot(item, baseline(
                "contains", {"interface": "can0"},
                "stable.devices.data.socketcan.data"))
            self.assertEqual(report["overall"], "fail")

    def test_device_contains_incomplete_candidates_are_unknown_without_match(self):
        for devices in ([{}], [{"interface": None}],
                        [{"interface": "can1"}, {"node": "can0"}],
                        [{"interface": "can1"}, None]):
            for required, status in ((True, "unknown"), (False, "skipped")):
                with self.subTest(devices=devices, required=required):
                    item = grouped_snapshot("devices", "socketcan", "ok", devices)
                    report = check_snapshot(item, baseline(
                        "contains", {"interface": "can0"},
                        "stable.devices.data.socketcan.data", required=required))
                    self.assertEqual(report["overall"], status)

    def test_device_contains_confirmed_match_wins_over_unknown_candidates(self):
        devices = [{"interface": None}, {"node": "can0"},
                   {"interface": "can0", "driver": None}, None]
        for values in (devices, devices[::-1]):
            item = grouped_snapshot("devices", "socketcan", "ok", values)
            report = check_snapshot(item, baseline(
                "contains", {"interface": "can0"},
                "stable.devices.data.socketcan.data"))
            self.assertEqual(report["overall"], "pass")

    def test_device_contains_never_bypasses_non_ok_probe(self):
        for status in ("error", "unavailable", "partial", "permission_denied"):
            item = grouped_snapshot(
                "devices", "socketcan", status, [{"interface": "can0"}])
            report = check_snapshot(item, baseline(
                "contains", {"interface": "can0"},
                "stable.devices.data.socketcan.data"))
            self.assertEqual(report["overall"], "unknown")
            self.assertEqual(report["results"][0]["evidence_path"],
                             "stable.devices.data.socketcan.status")
        devices = [{"interface": "can0", "probe": {
            "status": "unavailable", "data": None}}]
        item = grouped_snapshot("devices", "socketcan", "ok", devices)
        self.assertEqual(check_snapshot(item, baseline(
            "contains", {"interface": "can0", "probe": {"data": None}},
            "stable.devices.data.socketcan.data"))["overall"], "unknown")

    def test_can_presence_ignores_unreferenced_bitrate_probe(self):
        path = "stable.devices.data.socketcan.data"
        for status in ("unavailable", "partial", "permission_denied"):
            devices = [{"interface": "can0", "bitrate_bps": {
                "status": status, "data": None,
                "message": "Synthetic bitrate probe unavailable.",
            }}]
            item = grouped_snapshot("devices", "socketcan", "ok", devices)
            for value, expected_status in (({"interface": "can0"}, "pass"),
                                            ({"interface": "can1"}, "fail")):
                with self.subTest(status=status, value=value):
                    report = check_snapshot(item, baseline(
                        "contains", value, path))
                    self.assertEqual(report["overall"], expected_status)
                    self.assertEqual(report["results"][0]["actual"], devices)

    def test_can_bitrate_checks_and_whole_container_eq_remain_strict(self):
        path = "stable.devices.data.socketcan.data"
        for status, data, expected_status in (
                ("unavailable", None, "unknown"),
                ("partial", 500000, "unknown"),
                ("ok", None, "unknown"),
                ("ok", 500000, "pass")):
            devices = [{"interface": "can0", "bitrate_bps": {
                "status": status, "data": data,
            }}]
            item = grouped_snapshot("devices", "socketcan", "ok", devices)
            rules = [
                baseline("contains", {"interface": "can0", "bitrate_bps": {
                    "data": 500000}}, path),
                baseline("eq", devices, path),
                baseline("min", 400000, path + ".0.bitrate_bps.data"),
            ]
            for config in rules:
                with self.subTest(status=status, rule=config["rules"][0]):
                    self.assertEqual(
                        check_snapshot(item, config)["overall"], expected_status)

    def test_subset_checks_intermediate_probe_status_in_referenced_field(self):
        devices = [{"details": {"status": "partial", "data": {
            "interface": "can0", "bitrate_bps": 500000,
        }}}]
        item = grouped_snapshot("devices", "socketcan", "ok", devices)
        report = check_snapshot(item, baseline(
            "contains", {"details": {"data": {"interface": "can0"}}},
            "stable.devices.data.socketcan.data"))
        self.assertEqual(report["overall"], "unknown")

    def test_contains_recursive_dictionary_subset(self):
        for actual, expected, status in (
                ([{"info": {"id": "x", "unused": None}, "extra": 1}],
                 {"info": {"id": "x"}}, "pass"),
                ([{"info": {}}], {"info": {"id": "x"}}, "unknown"),
                ([{"info": None}], {"info": {"id": "x"}}, "unknown"),
                ([{"id": "other"}], {"id": "x", "node": "/dev/video0"}, "unknown"),
                ([{"id": True}], {"id": 1}, "fail"),
                ([{"id": None}], {"id": None}, "unknown")):
            report = check_snapshot(snapshot({"items": actual}), baseline(
                "contains", expected, "stable.cpu.data.items"))
            self.assertEqual(report["overall"], status)

    def test_non_dictionary_contains_retains_existing_semantics(self):
        for actual, expected, status in (
                (["a", "a", "b"], "a", "pass"),
                (["a", "b"], "c", "fail"),
                ([[1, 2]], [1, 2], "pass"),
                ([[1, 2]], [2, 1], "fail"),
                ([1], True, "fail"),
                ([None, "a"], "a", "pass"),
                ("can0 can1", "can0", "pass"),
                ({"id": "a", "extra": 1}, "id", "pass"),
                ({"id": "a"}, {"id": "a"}, "unknown"),
                (None, {"id": "a"}, "unknown")):
            with self.subTest(actual=actual, expected=expected):
                report = check_snapshot(snapshot({"items": actual}), baseline(
                    "contains", expected, "stable.cpu.data.items"))
                self.assertEqual(report["overall"], status)

    def test_type_aware_equality_and_null(self):
        for actual, expected, status in (
                (True, 1, "fail"), (8, "8", "fail"),
                (None, None, "unknown"), ({"x": True}, {"x": 1}, "fail"),
                ([1, 2], [2, 1], "fail"), (8, 8.0, "pass")):
            with self.subTest(actual=actual):
                result = check_snapshot(snapshot({"item": actual}), baseline(
                    "eq", expected, "stable.cpu.data.item"))
                self.assertEqual(result["overall"], status)

    def test_eq_null_cannot_pass_missing_or_null_evidence(self):
        for data in ({}, {"item": None}):
            report = check_snapshot(snapshot(data), baseline(
                "eq", None, "stable.cpu.data.item"))
            self.assertEqual(report["overall"], "unknown")
            rule = report["results"][0]
            self.assertEqual(rule["status"], "unknown")
            self.assertIsNone(rule["actual"])
            self.assertIsNone(rule["expected"])
            self.assertEqual(rule["actual_present"], "item" in data)
            self.assertEqual(rule["evidence_path"], "stable.cpu.data.item")

    def test_all_operations_block_null_evidence(self):
        for op, expected in (("eq", None), ("min", 0), ("max", 0),
                             ("contains", "item")):
            for required, status in ((True, "unknown"), (False, "skipped")):
                report = check_snapshot(snapshot({"item": None}), baseline(
                    op, expected, "stable.cpu.data.item", required=required))
                self.assertEqual(report["overall"], status)
                self.assertEqual(report["results"][0]["status"], status)

    def test_container_equality_compares_ordinary_null_descendants(self):
        for data in ({"nested": None}, [None], [{"node": None}]):
            report = check_snapshot(snapshot({"item": data}), baseline(
                "eq", data, "stable.cpu.data.item"))
            self.assertEqual(report["overall"], "pass")
            self.assertEqual(report["results"][0]["evidence_path"],
                             "stable.cpu.data.item")

    def test_uncomparable_actual_values_are_unknown(self):
        for actual in ("8", True, None, [], {}, float("inf")):
            result = check_snapshot(snapshot({"logical_cores": actual}),
                                    baseline("min", 4))
            self.assertEqual(result["overall"], "unknown")
            self.assertTrue(result["results"][0]["actual_present"])

    def test_missing_fields_and_bad_probe_status(self):
        samples = []
        for path in (("stable",), ("stable", "cpu"), ("stable", "cpu", "status"),
                     ("stable", "cpu", "data"),
                     ("stable", "cpu", "data", "logical_cores")):
            item = snapshot()
            node = item
            for key in path[:-1]:
                node = node[key]
            del node[path[-1]]
            samples.append(item)
        for status in ("error", "unavailable", "unsupported", "permission_denied"):
            item = snapshot()
            item["stable"]["cpu"]["status"] = status
            samples.append(item)
        item = snapshot()
        item["stable"]["cpu"]["data"] = None
        samples.append(item)
        for item in samples:
            result = check_snapshot(item, baseline())
            self.assertEqual(result["overall"], "unknown")
            self.assertTrue(result["results"][0]["evidence_path"])

    def test_list_index_paths(self):
        item = snapshot({"devices": [{"name": "gpu"}]})
        for index, status in (("0", "pass"), ("1", "unknown"),
                              ("-1", "unknown"), ("999999999999999", "unknown"),
                              ("9" * 5000, "unknown")):
            result = check_snapshot(item, baseline(
                "eq", "gpu", "stable.cpu.data.devices.{}.name".format(index)))
            self.assertEqual(result["overall"], status)

    def test_missing_and_null_have_distinct_evidence(self):
        missing = check_snapshot(snapshot({}), baseline())["results"][0]
        null = check_snapshot(snapshot({"logical_cores": None}),
                              baseline("min", 4))["results"][0]
        self.assertIsNone(missing["actual"])
        self.assertIsNone(null["actual"])
        self.assertFalse(missing["actual_present"])
        self.assertTrue(null["actual_present"])
        self.assertEqual(missing["status"], "unknown")
        self.assertEqual(null["status"], "unknown")

    def test_optional_rules_and_overall(self):
        config = baseline(value=16, required=False)
        result = check_snapshot(snapshot(), config)
        self.assertEqual(result["overall"], "warning")
        config["rules"][0]["path"] = "stable.cpu.data.missing"
        result = check_snapshot(snapshot(), config)
        self.assertEqual(result["overall"], "skipped")
        self.assertFalse(result["results"][0]["actual_present"])
        config["rules"].append(baseline()["rules"][0])
        config["rules"][0]["id"] = "optional"
        self.assertEqual(check_snapshot(snapshot(), config)["overall"], "pass")
        config["rules"].append(dict(
            baseline(path="stable.cpu.data.missing")["rules"][0], id="missing"))
        self.assertEqual(check_snapshot(snapshot(), config)["overall"], "unknown")
        config["rules"].append(dict(baseline(value=99)["rules"][0], id="fail"))
        self.assertEqual(check_snapshot(snapshot(), config)["overall"], "fail")

    def test_empty_rules_and_schema(self):
        empty = {"schema_version": "1.0", "rules": []}
        self.assertEqual(check_snapshot(snapshot(), empty)["overall"], "skipped")
        for item in (None, {}, dict(snapshot(), schema_version="2.0")):
            self.assertEqual(check_snapshot(item, baseline())["overall"], "unknown")
            self.assertEqual(check_snapshot(item, empty)["overall"], "unknown")
            self.assertEqual(check_snapshot(
                item, baseline(required=False))["overall"], "unknown")

    def test_invalid_configuration_raises_before_snapshot_evaluation(self):
        invalid = [None, {}, {"schema_version": "2.0", "rules": []},
                   {"schema_version": "1.0", "rules": {}}]
        for patch in ({"id": ""}, {"id": []}, {"path": "dynamic.load"},
                      {"path": "dynamic.memory.status"},
                      {"path": "dynamic..data"}, {"path": "dynamic.memory.data."},
                      {"path": "metadata.memory.data"},
                      {"path": "stable.cpu.status"}, {"path": "stable..data"},
                      {"path": "stable.cpu.data."}, {"path": None},
                      {"op": "gte"}, {"op": []}, {"required": "true"},
                      {"op": "min", "value": "4"},
                      {"op": "max", "value": True},
                      {"value": float("nan")}, {"value": object()},
                      {"requred": True}):
            rule = dict(baseline()["rules"][0], **patch)
            invalid.append({"schema_version": "1.0", "rules": [rule]})
        for missing in ("id", "path", "op", "value"):
            config = baseline()
            del config["rules"][0][missing]
            invalid.append(config)
        duplicate = baseline()
        duplicate["rules"] *= 2
        invalid.extend([duplicate, {"schema_version": "1.0", "rules": [None]}])
        for config in invalid:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    check_snapshot({}, config)

    def test_default_required_and_nonmutation(self):
        config = baseline()
        del config["rules"][0]["required"]
        item = snapshot()
        saved = copy.deepcopy((item, config))
        report = check_snapshot(item, config)
        self.assertTrue(report["results"][0]["required"])
        self.assertEqual((item, config), saved)


class DynamicSnapshotTests(unittest.TestCase):
    @staticmethod
    def memory_snapshot():
        item = snapshot()
        item["dynamic"] = {"memory": {
            "status": "ok", "data": {"available_bytes": 4096},
        }}
        return item

    def test_explicit_dynamic_thresholds_pass_and_fail(self):
        item = self.memory_snapshot()
        path = "dynamic.memory.data.available_bytes"
        for op, value, status in (
                ("min", 4096, "pass"), ("min", 4097, "fail"),
                ("max", 4096, "pass"), ("max", 4095, "fail"),
                ("eq", 4096, "pass"), ("eq", 0, "fail")):
            with self.subTest(op=op, value=value):
                result = check_snapshot(item, baseline(op, value, path))
                self.assertEqual(result["overall"], status)
                rule = result["results"][0]
                self.assertEqual(rule["actual"], 4096)
                self.assertEqual(rule["expected"], value)
                self.assertEqual(rule["evidence_path"], path)
                self.assertTrue(rule["message"])

    def test_dynamic_missing_and_uncomparable_evidence_remains_unknown(self):
        cases = []
        for path in (("dynamic",), ("dynamic", "memory"),
                     ("dynamic", "memory", "status"),
                     ("dynamic", "memory", "data"),
                     ("dynamic", "memory", "data", "available_bytes")):
            item = self.memory_snapshot()
            node = item
            for key in path[:-1]:
                node = node[key]
            del node[path[-1]]
            cases.append(item)
        for root in (None, [], {}):
            item = self.memory_snapshot()
            item["dynamic"] = root
            cases.append(item)
        for value in (None, "4096", True):
            item = self.memory_snapshot()
            item["dynamic"]["memory"]["data"]["available_bytes"] = value
            cases.append(item)
        item = self.memory_snapshot()
        item["dynamic"]["memory"]["data"] = None
        cases.append(item)
        for item in cases:
            for required, status in ((True, "unknown"), (False, "skipped")):
                report = check_snapshot(item, baseline(
                    "min", 1024, "dynamic.memory.data.available_bytes",
                    required=required))
                self.assertEqual(report["overall"], status)
                self.assertTrue(report["results"][0]["evidence_path"].startswith(
                    "dynamic"))

    def test_dynamic_probe_status_and_schema_gates(self):
        for status in ("error", "unavailable", "unsupported",
                       "permission_denied", "partial", None):
            item = self.memory_snapshot()
            item["dynamic"]["memory"]["status"] = status
            result = check_snapshot(item, baseline(
                "min", 1024, "dynamic.memory.data.available_bytes"))
            self.assertEqual(result["overall"], "unknown")
            self.assertEqual(result["results"][0]["evidence_path"],
                             "dynamic.memory.status")
        item = self.memory_snapshot()
        item["schema_version"] = "2.0"
        self.assertEqual(check_snapshot(item, baseline(
            "min", 1024, "dynamic.memory.data.available_bytes"))[
                "overall"], "unknown")

    def test_dynamic_nested_probe_status_is_not_bypassed(self):
        item = self.memory_snapshot()
        item["dynamic"]["memory"]["data"]["sample"] = {
            "status": "unavailable", "data": {"available_bytes": 4096},
        }
        result = check_snapshot(item, baseline(
            "min", 1024, "dynamic.memory.data.sample.data.available_bytes"))
        self.assertEqual(result["overall"], "unknown")
        self.assertEqual(result["results"][0]["evidence_path"],
                         "dynamic.memory.data.sample.status")
        self.assertEqual(check_snapshot(item, baseline(
            "min", 1024, "dynamic.memory.data.available_bytes"))[
                "overall"], "pass")

    def test_compare_still_ignores_all_dynamic_changes(self):
        old = self.memory_snapshot()
        cases = [
            {"memory": {"status": "ok", "data": {"available_bytes": 0}}},
            {"memory": {"status": "unavailable", "data": None}},
            {},
            None,
        ]
        for dynamic in cases:
            new = copy.deepcopy(old)
            new["dynamic"] = dynamic
            self.assertEqual(compare_snapshots(old, new), {
                "status": "equal", "equal": True, "differences": []})
        new = copy.deepcopy(old)
        del new["dynamic"]
        self.assertEqual(compare_snapshots(old, new)["status"], "equal")

    def test_required_dynamic_unknown_prevents_overall_pass(self):
        config = baseline()
        config["rules"].append(dict(
            baseline("min", 1024, "dynamic.memory.data.missing")["rules"][0],
            id="memory"))
        report = check_snapshot(self.memory_snapshot(), config)
        self.assertEqual([rule["status"] for rule in report["results"]],
                         ["pass", "unknown"])
        self.assertEqual(report["overall"], "unknown")


if __name__ == "__main__":
    unittest.main()
