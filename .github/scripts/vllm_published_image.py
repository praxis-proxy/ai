# SPDX-License-Identifier: Apache-2.0
"""Resolve the published text GPU image from its registry metadata."""

import base64
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REGISTRY = "ghcr.io"
MANIFEST_TYPES = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))
DIGEST = re.compile(r"sha256:[a-f0-9]{64}")


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def request_json(url, headers):
    request = Request(url)
    for name, value in headers.items():
        request.add_unredirected_header(name, value)
    with urlopen(request, timeout=30) as response:
        payload = response.read()
    return json.loads(payload), sha256(payload)


def matching_digest(repository, tag, expected_labels, fetch):
    manifest, digest = fetch(f"manifests/{tag}")
    if "manifests" in manifest:
        amd64 = [image["digest"] for image in manifest["manifests"]
                 if image.get("platform", {}).get("os") == "linux"
                 and image.get("platform", {}).get("architecture") == "amd64"]
        if len(amd64) != 1 or not DIGEST.fullmatch(amd64[0]):
            raise ValueError(f"{repository}:{tag} must have one Linux amd64 image")
        manifest, digest = fetch(f"manifests/{amd64[0]}")
        if digest != amd64[0]:
            raise ValueError("published platform manifest digest mismatch")

    config_digest = manifest["config"]["digest"]
    if not DIGEST.fullmatch(config_digest):
        raise ValueError("invalid published image config digest")
    config, actual_config_digest = fetch(f"blobs/{config_digest}")
    if config_digest != actual_config_digest:
        raise ValueError("published image config digest mismatch")
    if (config.get("os"), config.get("architecture")) != ("linux", "amd64"):
        raise ValueError(f"{repository}:{tag} must be a Linux amd64 image")
    labels = config.get("config", {}).get("Labels") or {}
    for key, expected in expected_labels.items():
        if labels.get(key) != expected:
            raise ValueError(f"{repository}:{tag} has mismatched {key}. Publish the matching GPU image first.")
    return digest


def main():
    spec = json.loads(Path("vllm/images.json").read_text(encoding="utf-8"))
    registry, _, repository = spec["registry"].partition("/")
    if registry != REGISTRY or not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*", repository):
        raise ValueError("expected a GHCR image repository")
    image = spec["images"]["text"]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", image["tag"]):
        raise ValueError("invalid GHCR image tag")
    if not re.fullmatch(r"[a-f0-9]{40}", image["revision"]):
        raise ValueError("full qualification requires a pinned model revision")
    expected = {
        "praxis.vllm.containerfile-sha256": hashlib.sha256(Path("vllm/Containerfile").read_bytes()).hexdigest(),
        "praxis.vllm.inference-model": image["model"],
        "praxis.vllm.inference-revision": image["revision"],
    }
    credentials = f"{os.environ['GITHUB_ACTOR']}:{os.environ['GHCR_TOKEN']}".encode()
    authorization = "Basic " + base64.b64encode(credentials).decode("ascii")
    query = urlencode({"scope": f"repository:{repository}:pull", "service": REGISTRY})
    token, _ = request_json(f"https://{REGISTRY}/token?{query}", {"Authorization": authorization})

    def fetch(path):
        return request_json(f"https://{REGISTRY}/v2/{repository}/{path}",
                            {"Authorization": f"Bearer {token['token']}", "Accept": MANIFEST_TYPES})

    digest = matching_digest(repository, image["tag"], expected, fetch)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"digest={digest}", file=output)
    print(f"Validated {REGISTRY}/{repository}@{digest} for full GPU qualification")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, URLError) as error:
        raise SystemExit(f"Published GPU image preflight failed: {error}") from None
