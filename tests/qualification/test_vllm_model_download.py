# SPDX-License-Identifier: Apache-2.0
"""Execute the actual image download recipes with a rate-limited Hub stub."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ModelDownloadTest(unittest.TestCase):
    def run_download(self, filename, succeed, revision="immutable-revision"):
        mismatch = revision != "immutable-revision"
        source = (ROOT / "vllm" / filename).read_text()
        recipe = source.split("RUN --mount=type=secret,id=hf_token ", 1)[1].split("\n\n", 1)[0]
        recipe = recipe.replace("\\\n", "\n")
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory).as_posix()
            setup = r'''set -eu
attempts=0
hf() {
    attempts=$((attempts + 1))
    test "${1-}" = download &&
    test "${2-}" = owner/model &&
    test "${3-}" = --local-dir &&
    test "${4-}" = "$MODEL_CACHE_DIR/owner/model" &&
    test "${5-}" = --revision &&
    test "${6-}" = immutable-revision || {
        printf '%s\n' 'Unexpected hf download arguments' >&2
        exit 2
    }
    mkdir -p "$4/original" "$4/.cache/huggingface/download"
    printf weights > "$4/weights.bin"
    printf '%s\n' "$attempts" >> "$MODEL_CACHE_DIR/attempts"
    if [ "$SUCCEED" = yes ] && [ "$attempts" -eq 6 ]; then return 0; fi
    printf '429 Too Many Requests\n' >&2
    return 1
}
sleep() { printf '%s\n' "$1" >> "$MODEL_CACHE_DIR/waits"; }
'''
            result = subprocess.run(
                [os.environ.get("PRAXIS_TEST_BASH", "bash"), "-c", setup + recipe],
                env={**os.environ, "MODEL_CACHE_DIR": cache, "INFERENCE_MODEL": "owner/model",
                     "INFERENCE_REVISION": revision, "SUCCEED": "yes" if succeed else "no"},
                capture_output=True, text=True,
            )
            if mismatch:
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Unexpected hf download arguments", result.stderr)
                self.assertFalse(Path(directory, "waits").exists())
                return
            self.assertEqual(result.returncode, 0 if succeed else 1, result.stderr)
            self.assertEqual(Path(directory, "attempts").read_text().splitlines(), [str(i) for i in range(1, 7)])
            self.assertEqual(Path(directory, "waits").read_text().splitlines(), ["60", "120", "240", "300", "300"])
            self.assertEqual(Path(directory, "owner/model/weights.bin").read_text(), "weights")
            self.assertEqual(Path(directory, "owner/model/original").exists(), not succeed)

    def test_wrong_revision_fails_even_inside_until(self):
        for image in ("Containerfile", "Containerfile.cpu"):
            with self.subTest(image=image):
                self.run_download(image, True, revision="wrong-revision")

    def test_recovers_after_repeated_metadata_rate_limits(self):
        for image in ("Containerfile", "Containerfile.cpu"):
            with self.subTest(image=image):
                self.run_download(image, True)

    def test_persistent_failure_is_bounded_and_preserves_partial_download(self):
        for image in ("Containerfile", "Containerfile.cpu"):
            with self.subTest(image=image):
                self.run_download(image, False)


if __name__ == "__main__":
    unittest.main()
