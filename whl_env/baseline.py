"""Pure snapshot comparison and explicit, hardware-independent expectations.

Only schema ``1.0`` is supported. Comparison returns ``status`` (equal, changed,
or unknown), tri-state ``equal``, and ``differences``. Comparison reads only
``stable``; metadata and dynamic values are always ignored. Unknown takes
precedence over changed without discarding known changes. Missing fields are
unknown; ordinary null fields compare as JSON values (null equals null), not as
a health conclusion. Identified list additions/removals are changes. Lists use a shared,
unique id/name/device/path/interface/node when possible, otherwise order changes
count as changes. Nested probe envelopes obey the same status/data requirements
as outer sections; an outer ok never overrides a nested unavailable/partial result.
Probe data that is itself null always yields unknown. After validating envelopes,
comparison reads only their data; source/issues and other probe metadata are
ignored. Identified list items are compared independently so unknown evidence in
one device does not hide known changes in another.

Checks accept explicit dot-separated paths rooted at ``stable.<section>.data``
or ``dynamic.<section>.data``, with identical probe-status and missing-evidence
requirements; numeric segments index lists. ``eq`` uses type-aware JSON equality,
``min``/``max`` are inclusive numeric bounds. ``contains`` means substring, list
membership, or dictionary-key membership. For a dictionary expectation and list target,
``contains`` recursively matches the expected dictionary as a subset. A confirmed
match wins over incomplete candidates; without a match, any candidate with a
missing/null checked field yields unknown. Unchecked fields, including failed
probes such as CAN bitrate, are ignored in this mode. Probe envelopes along the
target path and within referenced fields must still be ok. Other operations,
including whole-container ``eq``, strictly check all descendant probe envelopes.
Rules targeting an actual null value yield unknown, including ``eq null``.
Container equality may compare ordinary null descendants as JSON values.
Invalid rules raise ValueError before evaluation.
Required rules produce pass/fail/unknown. Optional rules (required=false) produce
pass/warning/skipped; skipped means evidence was unavailable, not success.
Overall precedence is fail > unknown > warning > pass > skipped. No rules or
only skipped rules yield skipped. Incompatible snapshots always yield unknown.

Example::

    baseline = {"schema_version": "1.0", "rules": [
        {"id": "cores", "path": "stable.cpu.data.logical_cores",
         "op": "min", "value": 4, "required": True}]}
    report = check_snapshot(snapshot, baseline)

Device-presence rule (extra device fields and repeated entries are allowed)::

    {"id": "can0", "path": "stable.devices.data.socketcan.data",
     "op": "contains", "value": {"interface": "can0"}, "required": True}

Dynamic threshold rule (does not affect snapshot comparison)::

    {"id": "free-memory", "path": "dynamic.memory.data.available_bytes",
     "op": "min", "value": 1073741824, "required": True}

Expected values must be supplied by the caller, never inferred from the host.
"""

import json
import math


_SCHEMA_VERSION = "1.0"
_MISSING = object()
_IDENTITY_KEYS = ("id", "name", "device", "path", "interface", "node")
_PROBE_STATUSES = ("ok", "error", "unavailable", "unsupported",
                   "permission_denied", "partial")


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or math.isfinite(value)))


def _is_json(value):
    if value is None or isinstance(value, (str, bool)) or _is_number(value):
        return True
    if isinstance(value, list):
        return all(_is_json(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json(item)
                   for key, item in value.items())
    return False


def _json_equal(left, right):
    if _is_number(left) and _is_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (left.keys() == right.keys()
                and all(_json_equal(left[key], right[key]) for key in left))
    if isinstance(left, list):
        return (len(left) == len(right)
                and all(_json_equal(a, b) for a, b in zip(left, right)))
    return left == right


def _snapshot_problem(snapshot):
    if not isinstance(snapshot, dict):
        return "Snapshot must be an object."
    if snapshot.get("schema_version") != _SCHEMA_VERSION:
        return "Missing or incompatible snapshot schema_version; expected 1.0."
    return None


def _difference(results, status, path, old, new, message):
    results.append({
        "status": status,
        "path": path,
        "old": None if old is _MISSING else old,
        "new": None if new is _MISSING else new,
        "old_present": old is not _MISSING,
        "new_present": new is not _MISSING,
        "message": message,
    })


def _identity_token(value):
    if isinstance(value, str) and value:
        return ("string", value)
    if _is_number(value):
        return ("number", value)
    return None


def _identity_key(old, new):
    items = old + new
    if not items or not all(isinstance(item, dict) for item in items):
        return None
    for key in _IDENTITY_KEYS:
        tokens = [[_identity_token(item.get(key)) for item in values]
                  for values in (old, new)]
        if all(None not in values and len(set(values)) == len(values)
               for values in tokens):
            return key
    return None


def _is_probe(value):
    return (isinstance(value, dict)
            and ("data" in value
                 or ("status" in value and value["status"] in _PROBE_STATUSES)))


def _probe_issue(value):
    if not _is_probe(value):
        return None
    if value.get("status") != "ok":
        return "status", "Nested probe status is not ok: {!r}.".format(
            value.get("status"))
    if "data" not in value or value["data"] is None:
        return "data", "Nested probe data is missing or null."
    return None


def _nested_probe_issue(value, path):
    issue = _probe_issue(value)
    if issue:
        return path + "." + issue[0], issue[1]
    children = ((("data", value["data"]),) if _is_probe(value)
                else value.items() if isinstance(value, dict)
                else enumerate(value) if isinstance(value, list) else ())
    for key, child in children:
        issue = _nested_probe_issue(child, path + "." + str(key))
        if issue:
            return issue
    return None


def _compare_value(old, new, path, results):
    if old is _MISSING or new is _MISSING:
        _difference(results, "unknown", path, old, new,
                    "Field is missing; equality cannot be established.")
    elif _is_probe(old) or _is_probe(new):
        before = old if isinstance(old, dict) else {}
        after = new if isinstance(new, dict) else {}
        if before.get("status") != "ok" or after.get("status") != "ok":
            _difference(results, "unknown", path + ".status",
                        before.get("status", _MISSING),
                        after.get("status", _MISSING),
                        "Both probe statuses must be ok.")
        elif ("data" not in before or "data" not in after
              or before["data"] is None or after["data"] is None):
            _difference(results, "unknown", path + ".data",
                        before.get("data", _MISSING),
                        after.get("data", _MISSING),
                        "Probe data is missing or null.")
        else:
            _compare_value(before["data"], after["data"], path + ".data", results)
    elif not _is_json(old) or not _is_json(new):
        _difference(results, "unknown", path, old, new,
                    "Value is not finite JSON data.")
    elif isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            _compare_value(old.get(key, _MISSING), new.get(key, _MISSING),
                           path + "." + key, results)
    elif isinstance(old, list) and isinstance(new, list):
        identity = _identity_key(old, new)
        if identity:
            old_items = {_identity_token(item[identity]): item for item in old}
            new_items = {_identity_token(item[identity]): item for item in new}
            for token in sorted(set(old_items) | set(new_items), key=repr):
                before = old_items.get(token, _MISSING)
                after = new_items.get(token, _MISSING)
                item_path = "{}[{}={}]".format(
                    path, identity, json.dumps(token[1], ensure_ascii=False))
                if before is _MISSING or after is _MISSING:
                    _difference(results, "changed", item_path, before, after,
                                "Identified list item was added or removed.")
                    present = after if before is _MISSING else before
                    issue = _nested_probe_issue(present, item_path)
                    if issue:
                        _difference(results, "unknown", item_path, before, after,
                                    "{} Evidence: {}.".format(issue[1], issue[0]))
                else:
                    _compare_value(before, after, item_path, results)
        elif len(old) != len(new):
            _difference(results, "changed", path, old, new,
                        "List length changed; no shared unique identity is available.")
            issue = (_nested_probe_issue(old, path)
                     or _nested_probe_issue(new, path))
            if issue:
                _difference(results, "unknown", path, old, new,
                            "{} Evidence: {}.".format(issue[1], issue[0]))
        else:
            for index, (before, after) in enumerate(zip(old, new)):
                _compare_value(before, after, "{}.{}".format(path, index), results)
    else:
        issue = (_nested_probe_issue(old, path)
                 or _nested_probe_issue(new, path))
        if issue:
            _difference(results, "unknown", path, old, new,
                        "{} Evidence: {}.".format(issue[1], issue[0]))
        elif not _json_equal(old, new):
            _difference(results, "changed", path, old, new, "Value changed.")


def compare_snapshots(old, new):
    """Compare only stable sections; never treat incomplete evidence as equal."""
    differences = []
    problems = [_snapshot_problem(snapshot) for snapshot in (old, new)]
    if any(problems):
        _difference(differences, "unknown", "schema_version",
                    old.get("schema_version", _MISSING)
                    if isinstance(old, dict) else _MISSING,
                    new.get("schema_version", _MISSING)
                    if isinstance(new, dict) else _MISSING,
                    " ".join(problem for problem in problems if problem))
    else:
        old_stable = old.get("stable", _MISSING)
        new_stable = new.get("stable", _MISSING)
        if (not isinstance(old_stable, dict)
                or not isinstance(new_stable, dict)
                or not old_stable or not new_stable):
            _difference(differences, "unknown", "stable", old_stable, new_stable,
                        "Both snapshots need nonempty stable sections.")
        elif not all(isinstance(key, str)
                     for key in list(old_stable) + list(new_stable)):
            _difference(differences, "unknown", "stable", old_stable, new_stable,
                        "Stable section names must be strings.")
        else:
            for section in sorted(set(old_stable) | set(new_stable)):
                before = old_stable.get(section, _MISSING)
                after = new_stable.get(section, _MISSING)
                path = "stable." + section
                if not isinstance(before, dict) or not isinstance(after, dict):
                    _difference(differences, "unknown", path, before, after,
                                "Stable section is missing or malformed.")
                elif before.get("status") != "ok" or after.get("status") != "ok":
                    _difference(differences, "unknown", path + ".status",
                                before.get("status", _MISSING),
                                after.get("status", _MISSING),
                                "Both probe statuses must be ok.")
                elif ("data" not in before or "data" not in after
                      or before["data"] is None or after["data"] is None):
                    _difference(differences, "unknown", path + ".data",
                                before.get("data", _MISSING),
                                after.get("data", _MISSING),
                                "Probe data is missing or null.")
                else:
                    _compare_value(before, after, path, differences)
    status = ("unknown" if any(item["status"] == "unknown"
                               for item in differences)
              else "changed" if differences else "equal")
    return {"status": status,
            "equal": None if status == "unknown" else status == "equal",
            "differences": differences}


def _validate_rules(baseline):
    if (not isinstance(baseline, dict)
            or baseline.get("schema_version") != _SCHEMA_VERSION):
        raise ValueError("Baseline schema_version must be 1.0.")
    rules = baseline.get("rules")
    if not isinstance(rules, list):
        raise ValueError("Baseline rules must be a list.")
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("Each rule must be an object.")
        if set(rule) - {"id", "path", "op", "value", "required"}:
            raise ValueError("Unknown rule configuration field.")
        identifier = rule.get("id")
        if (not isinstance(identifier, str) or not identifier.strip()
                or identifier in seen):
            raise ValueError("Rule ids must be nonempty and unique.")
        seen.add(identifier)
        path = rule.get("path")
        parts = path.split(".") if isinstance(path, str) else []
        if (len(parts) < 3 or parts[0] not in ("stable", "dynamic")
                or parts[2] != "data"
                or not all(parts)):
            raise ValueError(
                "Rule path must start with stable.<section>.data "
                "or dynamic.<section>.data.")
        op = rule.get("op")
        if not isinstance(op, str) or op not in ("eq", "min", "max", "contains"):
            raise ValueError("Rule op must be eq, min, max, or contains.")
        if "value" not in rule or not _is_json(rule["value"]):
            raise ValueError("Rule value must be finite JSON data.")
        if op in ("min", "max") and not _is_number(rule["value"]):
            raise ValueError("Numeric bounds require a numeric expected value.")
        if not isinstance(rule.get("required", True), bool):
            raise ValueError("Rule required must be a boolean.")
    return rules


def _resolve(snapshot, path, subset_contains=False):
    parts = path.split(".")
    root = parts[0]
    sections = snapshot.get(root)
    if not isinstance(sections, dict):
        return _MISSING, root, "{} sections are missing or malformed.".format(root)
    section = sections.get(parts[1])
    section_path = ".".join(parts[:2])
    if not isinstance(section, dict):
        return _MISSING, section_path, "Probe section is missing or malformed."
    if section.get("status") != "ok":
        return (_MISSING, section_path + ".status",
                "Probe status is not ok: {!r}.".format(section.get("status")))
    value = section.get("data", _MISSING)
    if value is _MISSING or value is None:
        return value, section_path + ".data", "Probe data is missing or null."
    for index, part in enumerate(parts[3:], 3):
        issue = _probe_issue(value)
        if issue:
            return _MISSING, ".".join(parts[:index]) + "." + issue[0], issue[1]
        if isinstance(value, dict):
            value = value.get(part, _MISSING)
        elif isinstance(value, list) and all("0" <= char <= "9" for char in part):
            # Compare lengths before int conversion, including on Python 3.11+.
            number = part.lstrip("0") or "0"
            value = (value[int(number)]
                     if len(number) <= len(str(len(value)))
                     and int(number) < len(value) else _MISSING)
        else:
            value = _MISSING
        if value is _MISSING:
            return value, ".".join(parts[:index + 1]), "Evidence field is missing."
    if not _is_json(value):
        return value, path, "Actual value is not finite JSON data."
    if value is None:
        return value, path, "Actual target value is null; evidence is unknown."
    issue = (None if subset_contains and isinstance(value, list)
             else _nested_probe_issue(value, path))
    if issue:
        return value, issue[0], issue[1]
    return value, path, None


def _matches_subset(actual, expected):
    if actual is _MISSING or actual is None:
        return None
    if _probe_issue(actual):
        return None
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        matches = [_matches_subset(actual.get(key, _MISSING), value)
                   for key, value in expected.items()]
        if None in matches:
            return None
        return all(matches)
    if _nested_probe_issue(actual, ""):
        return None
    return _json_equal(actual, expected)


def _evaluate(actual, op, expected):
    if op == "eq":
        return _json_equal(actual, expected)
    if op in ("min", "max"):
        if not _is_number(actual):
            return None
        return actual >= expected if op == "min" else actual <= expected
    if isinstance(actual, str) and isinstance(expected, str):
        return expected in actual
    if isinstance(actual, list):
        if isinstance(expected, dict):
            matches = [_matches_subset(item, expected) for item in actual]
            if True in matches:
                return True
            return None if None in matches else False
        return any(_json_equal(item, expected) for item in actual)
    if isinstance(actual, dict) and isinstance(expected, str):
        return expected in actual
    return None


def check_snapshot(snapshot, baseline):
    """Check explicit stable/dynamic rules, returning overall and rule evidence."""
    rules = _validate_rules(baseline)
    problem = _snapshot_problem(snapshot)
    results = []
    for rule in rules:
        required = rule.get("required", True)
        if problem:
            actual, evidence_path, message = _MISSING, "schema_version", problem
        else:
            actual, evidence_path, message = _resolve(
                snapshot, rule["path"],
                subset_contains=(rule["op"] == "contains"
                                 and isinstance(rule["value"], dict)))
        matched = None if message else _evaluate(
            actual, rule["op"], rule["value"])
        if matched is None:
            status = "unknown" if required else "skipped"
            if not message:
                message = (
                    "No confirmed match; checked fields or probe evidence are unknown."
                    if rule["op"] == "contains" and isinstance(actual, list)
                    and isinstance(rule["value"], dict)
                    else "Actual and expected values cannot be compared.")
        elif matched:
            status, message = "pass", "Expectation satisfied."
        else:
            status = "fail" if required else "warning"
            message = "Expectation not satisfied."
        results.append({
            "id": rule["id"], "path": rule["path"], "op": rule["op"],
            "required": required, "status": status,
            "actual": None if actual is _MISSING else actual,
            "actual_present": actual is not _MISSING,
            "expected": rule["value"], "evidence_path": evidence_path,
            "message": message,
        })
    statuses = {result["status"] for result in results}
    overall = next((status for status in
                    ("fail", "unknown", "warning", "pass", "skipped")
                    if status in statuses), "skipped")
    return {"overall": "unknown" if problem else overall,
            "results": results, "message": problem or "Rules evaluated."}
