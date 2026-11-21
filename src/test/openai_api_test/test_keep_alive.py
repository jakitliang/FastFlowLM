#!/usr/bin/env python3
"""Chat model idle expiry on a dedicated FastFlowLM test server."""

from __future__ import annotations

from datetime import datetime, timezone
import http.client
import json
import time
from typing import Any, Callable
from urllib.parse import urlparse

import flm_api
from flm_api import Api, case, expect


def request(api: Api, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    url = urlparse(api.url)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=api.timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def status(api: Api) -> list[dict[str, Any]]:
    code, reply = request(api, "/api/ps")
    expect(code == 200, f"/api/ps: {code} {reply!r}")
    return reply["models"]


def wait_for_status(api: Api, check: Callable[[list[dict[str, Any]]], bool],
                    timeout: float = 5.0) -> list[dict[str, Any]]:
    end = time.monotonic() + timeout
    while True:
        models = status(api)
        if check(models):
            return models
        expect(time.monotonic() < end, f"timed out with /api/ps: {models!r}")
        time.sleep(0.05)


@case
def invalid_keep_alive_is_rejected_before_model_load(api: Api) -> None:
    for path, content in (("/api/generate", {"prompt": "Hi"}), ("/api/chat", {"messages": []}),
                          ("/v1/completions", {"prompt": "Hi"}),
                          ("/v1/chat/completions", {"messages": []})):
        for value in (None, True, "5min", "1m junk", 2**31, [], {}):
            code, reply = request(api, path, {"model": "not-a-real-flm-model:0b",
                                             "keep_alive": value, **content})
            expect(code == 400 and reply["error"]["param"] == "keep_alive",
                   f"{path} with {value!r}: {code} {reply!r}")


@case
def idle_expiry_default_override_and_reload(api: Api) -> None:
    messages = [{"role": "user", "content": "Say hi."}]
    body = api.body(messages, max_tokens=1)
    started = datetime.now(timezone.utc)
    reply = api.post(body)
    expect(reply.status == 200 and "error" not in reply.body, f"default request: {reply!r}")
    expires = wait_for_status(api, lambda m: bool(m and m[0]["expires_at"]))[0]["expires_at"]
    deadline = datetime.fromisoformat(expires)
    expect(298 <= (deadline - datetime.now(timezone.utc)).total_seconds()
           and (deadline - started).total_seconds() >= 300, f"default deadline: {expires}")

    # A second status read should report the same deadline, not start a new timer.
    time.sleep(1.1)
    expect(status(api)[0]["expires_at"] == expires, "status moved the idle deadline")

    code, reply = request(api, "/api/chat", {"model": api.model, "messages": messages,
                           "stream": False, "options": {"num_predict": 1}, "keep_alive": "2s"})
    expect(code == 200 and "error" not in reply, f"short timeout request: {code} {reply!r}")
    models = wait_for_status(api, lambda m: bool(m and m[0]["expires_at"] not in (None, expires)))
    remaining = (datetime.fromisoformat(models[0]["expires_at"]) - datetime.now(timezone.utc)).total_seconds()
    expect(0 < remaining <= 3, f"2-second override reports {remaining} seconds remaining")
    wait_for_status(api, lambda m: not m)

    # The next completion cold-loads the model. Pin it, then unload it with no prompt.
    code, reply = request(api, "/v1/completions", {"model": api.model,
                           "prompt": "Hi", "max_tokens": 1, "keep_alive": -1})
    expect(code == 200 and "error" not in reply, f"reload request: {code} {reply!r}")
    wait_for_status(api, lambda m: bool(m and m[0]["expires_at"] is None))
    code, reply = request(api, "/api/generate", {"model": api.model, "keep_alive": 0})
    expect(code == 200 and reply.get("done_reason") == "unload", f"unload: {code} {reply!r}")
    expect(not status(api), "model still loaded after unload")


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
