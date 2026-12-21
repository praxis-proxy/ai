# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Record synthetic chat IDs at worker ingress and on HTTP 500 responses."""

import json

WORKER_INGRESS = "real-epp chat request "
WORKER_ERROR = "real-epp chat 500 "


async def record_request(request, call_next):
    if request.method != "POST" or request.url.path != "/v1/chat/completions":
        return await call_next(request)

    request_id = json.dumps(request.headers.get("x-request-id"))
    print(WORKER_INGRESS + request_id, flush=True)
    response = await call_next(request)
    if response.status_code == 500:
        print(WORKER_ERROR + request_id, flush=True)
    return response
