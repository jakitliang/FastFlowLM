"""Model idle expiry on a dedicated FastFlowLM server."""

from datetime import datetime, timezone
import json
import os
import time
from urllib.request import urlopen

import flm_api
from fixtures import user
from flm_api import Api, Skip, case, expect


def url(api: Api, path: str) -> str:
    return api.url.replace("/v1/chat/completions", path)


def status(api: Api) -> list[dict]:
    with urlopen(url(api, "/api/ps"), timeout=api.timeout) as response:
        return json.load(response)["models"]


def wait_for(api: Api, predicate) -> list[dict]:
    deadline = time.monotonic() + 5
    while True:
        models = status(api)
        if predicate(models):
            return models
        expect(time.monotonic() < deadline, f"unexpected /api/ps: {models!r}")
        time.sleep(0.05)


def isolated_only() -> None:
    if os.environ.get("FLM_TEST_KEEP_ALIVE") != "1":
        raise Skip("set FLM_TEST_KEEP_ALIVE=1 on an isolated server; this test unloads models")


@case
def invalid_keep_alive(api: Api) -> None:
    for path, fields in (("/api/generate", {"prompt": "Hi"}), ("/api/chat", {"messages": []}),
                         ("/v1/completions", {"prompt": "Hi"}), ("/v1/chat/completions", {"messages": []})):
        for value in (None, True, "5min", "1m junk", 2**31, [], {}):
            reply = api.post({"model": "nonexistent-test-model:0b", "keep_alive": value, **fields}, url(api, path))
            expect(reply.status == 400, f"{path} with {value!r}: {reply!r}")
            if path.startswith("/api/"):
                expect(isinstance(reply.body["error"], str) and "'keep_alive'" in reply.body["error"],
                       repr(reply.body))
            else:
                expect(reply.body["error"]["param"] == "keep_alive", repr(reply.body))


@case
def idle_expiry_and_reload(api: Api) -> None:
    isolated_only()
    body = api.body(user("Say hello."), max_tokens=4)
    api.ok(body)
    models = wait_for(api, lambda m: m and m[0]["expires_at"])
    expires = models[0]["expires_at"]
    remaining = (datetime.fromisoformat(expires.replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds()
    expect(298 <= remaining <= 300, f"default duration: {remaining}")
    expect(status(api)[0]["expires_at"] == expires, "status refreshed the deadline")

    reply = api.post({"model": api.model, "messages": user("Say hello."), "options": {"num_predict": 4},
                      "keep_alive": "1s500ms"}, url(api, "/api/chat"))
    expect(reply.status == 200 and "error" not in reply.body, f"native chat: {reply!r}")
    models = wait_for(api, lambda m: m and m[0]["expires_at"] not in (None, expires))
    remaining = (datetime.fromisoformat(models[0]["expires_at"].replace("Z", "+00:00")) -
                 datetime.now(timezone.utc)).total_seconds()
    expect(0 < remaining <= 1.5, f"custom duration: {remaining}")
    wait_for(api, lambda m: not m)

    reply = api.post({"model": api.model, "prompt": "Say hello.", "max_tokens": 4, "keep_alive": -1},
                     url(api, "/v1/completions"))
    expect(reply.status == 200 and "error" not in reply.body, f"reload: {reply!r}")
    wait_for(api, lambda m: m and m[0]["expires_at"] is None)
    time.sleep(1.6)
    expect(status(api)[0]["expires_at"] is None, "pinned model acquired a deadline")
    reply = api.post({"model": api.model, "keep_alive": 0}, url(api, "/api/generate"))
    expect(reply.status == 200 and reply.body.get("done_reason") == "unload", f"unload: {reply!r}")
    expect(not status(api), "explicit unload did not release model")
    api.ok({**body, "keep_alive": 0})
    wait_for(api, lambda m: not m)


@case
def streaming_deadline_starts_after_completion(api: Api) -> None:
    isolated_only()
    body = api.body(user("List the numbers from 1 to 200, one per line."), max_tokens=96,
                    min_tokens=96, stream=True, keep_alive="2s")
    start = time.monotonic()
    checked = False
    with api._open(body) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if not checked and time.monotonic() - start > 2 and line.startswith(b"data:"):
                models = status(api)
                expect(models and models[0]["expires_at"] is None, f"deadline active during stream: {models!r}")
                checked = True
        else:
            raise AssertionError("stream ended without [DONE]")
    expect(checked, "stream did not run long enough to test expiry")
    models = wait_for(api, lambda m: m and m[0]["expires_at"])
    remaining = (datetime.fromisoformat(models[0]["expires_at"].replace("Z", "+00:00")) -
                 datetime.now(timezone.utc)).total_seconds()
    expect(0 < remaining <= 2, f"stream deadline: {remaining}")
    wait_for(api, lambda m: not m)


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
