#!/usr/bin/env python3
"""Fetch the pinned public model fixture, verifying every downloaded byte."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

manifest = json.loads((Path(__file__).resolve().parents[1] / "tests/fixtures/embedded-classifier/model.json").read_text())
for entry in manifest["files"]:
    target = Path(sys.argv[1]) / entry["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
        url = f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/{entry['file']}"
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Integrity failure: {entry['file']}")
        target.write_bytes(data)
    print(entry["file"], entry["sha256"])
