# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Check the real-EPP runner's SSE assertions without starting a cluster."""

from io import BytesIO
import json
import time
import unittest

from run import read_chat_events


def event(choices, completion_id="chatcmpl-test"):
    chunk = {"id": completion_id, "object": "chat.completion.chunk", "choices": choices}
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


TEXT_EVENTS = b"".join(
    event([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
    for text in ("one", " two")
)
DONE = b"data: [DONE]\n\n"


class ChatStreamTests(unittest.TestCase):
    def test_accepts_finish_and_done(self):
        finish = event([{"index": 0, "delta": {}, "finish_reason": "length"}])
        first_text, events = read_chat_events(
            BytesIO(TEXT_EVENTS + finish + DONE), "test", time.monotonic()
        )
        self.assertGreaterEqual(first_text, 0)
        self.assertEqual(events, 2)

    def test_rejects_empty_choices(self):
        finish = event([{"index": 0, "delta": {}, "finish_reason": "length"}])
        empty = event([])
        streams = (
            ("before finish", TEXT_EVENTS + empty + finish + DONE),
            ("after finish", TEXT_EVENTS + finish + empty + DONE),
        )
        for position, stream in streams:
            with (
                self.subTest(position=position),
                self.assertRaisesRegex(RuntimeError, "expected exactly one choice"),
            ):
                read_chat_events(BytesIO(stream), "test", time.monotonic())

    def test_accepts_text_in_finishing_chunk(self):
        first = event(
            [{"index": 0, "delta": {"content": "one"}, "finish_reason": None}]
        )
        finish = event(
            [{"index": 0, "delta": {"content": " two"}, "finish_reason": "stop"}]
        )
        _, events = read_chat_events(
            BytesIO(first + finish + DONE), "test", time.monotonic()
        )
        self.assertEqual(events, 2)

    def test_rejects_done_without_finish(self):
        with self.assertRaisesRegex(
            RuntimeError, "before choice 0 reported a finish reason"
        ):
            read_chat_events(BytesIO(TEXT_EVENTS + DONE), "test", time.monotonic())

    def test_rejects_finish_from_another_completion(self):
        finish = event(
            [{"index": 0, "delta": {}, "finish_reason": "stop"}], "chatcmpl-other"
        )
        with self.assertRaisesRegex(RuntimeError, "completion ID changed"):
            read_chat_events(
                BytesIO(TEXT_EVENTS + finish + DONE), "test", time.monotonic()
            )

    def test_rejects_missing_or_invalid_completion_id(self):
        for completion_id in (None, "", 7):
            with self.subTest(completion_id=completion_id):
                finish = event(
                    [{"index": 0, "delta": {}, "finish_reason": "stop"}], completion_id
                )
                with self.assertRaisesRegex(RuntimeError, "nonempty completion ID"):
                    read_chat_events(
                        BytesIO(TEXT_EVENTS + finish + DONE), "test", time.monotonic()
                    )

    def test_rejects_invalid_finish(self):
        for index, reason, message in (
            (1, "stop", "expected choice 0"),
            (0, "error", "invalid text finish reason"),
        ):
            with self.subTest(index=index, reason=reason):
                finish = event([{"index": index, "delta": {}, "finish_reason": reason}])
                with self.assertRaisesRegex(RuntimeError, message):
                    read_chat_events(
                        BytesIO(TEXT_EVENTS + finish + DONE), "test", time.monotonic()
                    )

    def test_rejects_text_after_finish(self):
        finish = event([{"index": 0, "delta": {}, "finish_reason": "stop"}])
        with self.assertRaisesRegex(
            RuntimeError, "received a choice after it finished"
        ):
            read_chat_events(
                BytesIO(TEXT_EVENTS + finish + TEXT_EVENTS + DONE),
                "test",
                time.monotonic(),
            )

    def test_rejects_non_string_content(self):
        for content in (7, True):
            with (
                self.subTest(content=content),
                self.assertRaisesRegex(RuntimeError, "expected text or null"),
            ):
                invalid = event(
                    [
                        {
                            "index": 0,
                            "delta": {"content": content},
                            "finish_reason": "length",
                        }
                    ]
                )
                read_chat_events(
                    BytesIO(TEXT_EVENTS + invalid + DONE), "test", time.monotonic()
                )
