"""Safe local JSON and ZIP output helpers."""

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping


def _publish_temporary_file(temporary: str, path: Path, force: bool) -> None:
    if force:
        os.replace(temporary, path)
        return
    try:
        os.link(temporary, path)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output already exists: {path} (use --force to replace it)."
        ) from exc
    os.unlink(temporary)


def write_json(data: Any, destination: str, force: bool = False) -> None:
    """Write JSON to stdout or atomically create a private local file."""
    if destination == "-":
        json.dump(data, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return

    path = Path(destination)
    file_descriptor, temporary = tempfile.mkstemp(
        prefix=".whl-env-", dir=str(path.parent))
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
        _publish_temporary_file(temporary, path, force)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: str) -> Any:
    """Read one UTF-8 JSON artifact."""
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def write_zip(entries: Mapping[str, bytes], destination: str,
              force: bool = False) -> None:
    """Write an archive with private permissions and no-clobber by default."""
    path = Path(destination)
    file_descriptor, temporary = tempfile.mkstemp(
        prefix=".whl-env-", dir=str(path.parent))
    try:
        with os.fdopen(file_descriptor, "w+b") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, content in entries.items():
                    archive.writestr(name, content)
        _publish_temporary_file(temporary, path, force)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
