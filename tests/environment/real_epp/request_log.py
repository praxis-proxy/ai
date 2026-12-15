# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Record synthetic chat request IDs before vLLM validates the request."""

import json


async def record_request(request, call_next):
    if request.method == "POST" and request.url.path == "/v1/chat/completions":
        print(
            "real-epp chat request " + json.dumps(request.headers.get("x-request-id")),
            flush=True,
        )
    return await call_next(request)
