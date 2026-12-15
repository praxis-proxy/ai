# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / ".github/scripts/vllm_published_image.py"
SPEC = importlib.util.spec_from_file_location("vllm_published_image", SCRIPT)
image = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(image)


class PublishedImageTest(unittest.TestCase):
    def test_validates_metadata_without_downloading_layers(self):
        manifest_digest = "sha256:" + "a" * 64
        config_digest = "sha256:" + "b" * 64
        expected = {"praxis.vllm.inference-revision": "pinned"}
        manifest = {"config": {"digest": config_digest}}
        config = {"os": "linux", "architecture": "amd64", "config": {"Labels": expected}}
        responses = {
            "manifests/text": (manifest, manifest_digest),
            f"blobs/{config_digest}": (config, config_digest),
        }
        self.assertEqual(image.matching_digest("repo", "text", expected, responses.__getitem__), manifest_digest)

        responses["manifests/text"] = ({
            "manifests": [
                {"platform": {"os": "linux", "architecture": "arm64"}},
                {"platform": {"os": "linux", "architecture": "amd64"}, "digest": manifest_digest},
            ],
        }, "sha256:" + "c" * 64)
        responses[f"manifests/{manifest_digest}"] = (manifest, manifest_digest)
        self.assertEqual(image.matching_digest("repo", "text", expected, responses.__getitem__), manifest_digest)

        with self.assertRaisesRegex(ValueError, "mismatched .*inference-revision"):
            image.matching_digest("repo", "text", {"praxis.vllm.inference-revision": "other"},
                                  responses.__getitem__)
        responses[f"blobs/{config_digest}"] = (config, manifest_digest)
        with self.assertRaisesRegex(ValueError, "config digest mismatch"):
            image.matching_digest("repo", "text", expected, responses.__getitem__)
