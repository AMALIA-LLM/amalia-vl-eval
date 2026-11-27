import asyncio

import httpx
import pytest

from lmms_eval.tui import server


def _request(
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json: dict | None = None,
    authenticated: bool = True,
    cookies: dict[str, str] | None = None,
) -> httpx.Response:
    request_headers = dict(headers or {})
    if authenticated:
        request_headers.setdefault("Authorization", f"Bearer {server._TUI_TOKEN}")

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://tui.test", cookies=cookies) as client:
            return await client.request(method, path, headers=request_headers, json=json)

    return asyncio.run(send())


def test_default_tui_origins_are_exact_local_origins(monkeypatch):
    monkeypatch.delenv("LMMS_EVAL_TUI_ALLOWED_ORIGINS", raising=False)

    assert server._allowed_tui_origins() == (
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "https://tui.example/path",
        "https://user:pass@tui.example",
        "https://*.example.com",
        "https://tui .example",
        "https://tui.example?",
        "https://tui.example#",
        "https://:",
        "https://tui.example:not-a-port",
        "https://tui.example:65536",
    ],
)
def test_invalid_tui_origin_override_fails_closed(monkeypatch, value):
    monkeypatch.setenv("LMMS_EVAL_TUI_ALLOWED_ORIGINS", value)

    with pytest.raises(RuntimeError, match="LMMS_EVAL_TUI_ALLOWED_ORIGINS"):
        server._allowed_tui_origins()


def test_cors_allows_only_configured_origin():
    allowed = _request(
        "OPTIONS",
        "/eval/preview",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    denied = _request(
        "OPTIONS",
        "/eval/preview",
        headers={"Origin": "https://attacker.invalid", "Access-Control-Request-Method": "POST"},
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in allowed.headers
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers


def test_disallowed_origin_cannot_stop_job(monkeypatch):
    job_id = "disallowed-origin-stop"
    job = {"status": "running", "process": None}
    monkeypatch.setitem(server._jobs, job_id, job)

    response = _request(
        "POST",
        f"/eval/{job_id}/stop",
        headers={"Origin": "https://attacker.invalid"},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Origin not allowed"}
    assert "stopped" not in job


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("env_setup", "source .venv/bin/activate; touch /tmp/pwned"),
        ("env_vars", "OPENAI_API_KEY=$(cat ~/.ssh/id_rsa)"),
    ],
)
def test_preview_and_start_reject_request_environment_text(field, value):
    payload = {"model": "dummy", "tasks": ["mme"], field: value}

    for endpoint in ("/eval/preview", "/eval/start", "/eval/export-yaml"):
        response = _request("POST", endpoint, json=payload)
        assert response.status_code == 400
        assert response.json()["detail"] == "Request-level environment setup is disabled; configure the TUI server environment instead."


def test_preview_quotes_hostile_values_without_shell_prefix():
    request = server.PreviewRequest(
        model="demo; touch /tmp/model",
        model_args="token=$(touch /tmp/args)",
        tasks=["mme; touch /tmp/task", "task with spaces"],
        output_path="../logs; touch /tmp/path",
        device="cuda:0; touch /tmp/device",
    )

    preview = server._build_command(request)

    assert preview.startswith("python -m lmms_eval ")
    assert "source " not in preview
    assert "export " not in preview
    assert "'demo; touch /tmp/model'" in preview
    assert "'token=$(touch /tmp/args)'" in preview
    assert "'mme; touch /tmp/task,task with spaces'" in preview
    assert "'../logs; touch /tmp/path'" in preview
    assert "'cuda:0; touch /tmp/device'" in preview


def test_stream_launches_hostile_values_as_structured_argv(monkeypatch):
    request = server.EvalRequest(
        model="demo; touch /tmp/model",
        model_args="token=$(touch /tmp/args)",
        tasks=["mme; touch /tmp/task", "task with spaces"],
        output_path="../logs; touch /tmp/path",
        device="cuda:0; touch /tmp/device",
    )
    job_id = "structured-argv-test"
    monkeypatch.setitem(
        server._jobs,
        job_id,
        {
            "status": "starting",
            "argv": server._build_eval_argv(request),
            "process": None,
            "request": request,
        },
    )
    captured: dict[str, object] = {}

    class FakeProcess:
        stdout = None
        returncode = 0

        async def wait(self):
            return 0

    async def fake_exec(*argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return FakeProcess()

    async def shell_must_not_run(*args, **kwargs):
        raise AssertionError("create_subprocess_shell must not be called")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server.asyncio, "create_subprocess_shell", shell_must_not_run)

    async def consume() -> list[str]:
        return [event async for event in server._stream_output(job_id)]

    events = asyncio.run(consume())

    assert any('"type": "done"' in event for event in events)
    assert captured["argv"] == (
        server.sys.executable,
        "-m",
        "lmms_eval",
        "--model",
        "demo; touch /tmp/model",
        "--model_args",
        "token=$(touch /tmp/args)",
        "--tasks",
        "mme; touch /tmp/task,task with spaces",
        "--batch_size",
        "1",
        "--limit",
        "10",
        "--output_path",
        "../logs; touch /tmp/path",
        "--log_samples",
        "--verbosity",
        "INFO",
        "--device",
        "cuda:0; touch /tmp/device",
    )
    assert "sh" not in captured["argv"]
    assert "bash" not in captured["argv"]
    assert "zsh" not in captured["argv"]
    assert "-c" not in captured["argv"]
    assert captured["kwargs"] == {
        "stdout": server.asyncio.subprocess.PIPE,
        "stderr": server.asyncio.subprocess.STDOUT,
        "start_new_session": True,
        "cwd": server.get_repo_root() or None,
    }


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/health"),
        ("GET", "/logs/runs"),
        ("POST", "/eval/preview"),
        ("POST", "/eval/start"),
        ("POST", "/eval/some-job/stop"),
    ],
)
def test_requests_without_token_are_rejected(method, path):
    payload = {"model": "dummy", "tasks": ["mme"]} if method == "POST" else None

    response = _request(method, path, json=payload, authenticated=False)

    assert response.status_code == 401
    assert "access token" in response.json()["detail"]


def test_wrong_bearer_token_is_rejected():
    response = _request("GET", "/health", headers={"Authorization": "Bearer not-the-token"})

    assert response.status_code == 401


def test_wrong_token_cookie_is_rejected():
    response = _request("GET", "/health", authenticated=False, cookies={server.TUI_TOKEN_COOKIE: "not-the-token"})

    assert response.status_code == 401


def test_unauthenticated_request_cannot_start_job():
    jobs_before = dict(server._jobs)

    response = _request("POST", "/eval/start", json={"model": "dummy", "tasks": ["mme"]}, authenticated=False)

    assert response.status_code == 401
    assert server._jobs == jobs_before


def test_valid_bearer_token_is_accepted():
    response = _request("POST", "/eval/preview", json={"model": "dummy", "tasks": ["mme"]})

    assert response.status_code == 200


def test_valid_token_cookie_is_accepted():
    response = _request(
        "POST",
        "/eval/preview",
        json={"model": "dummy", "tasks": ["mme"]},
        authenticated=False,
        cookies={server.TUI_TOKEN_COOKIE: server._TUI_TOKEN},
    )

    assert response.status_code == 200


def test_query_token_sets_strict_httponly_cookie_and_strips_token():
    response = _request("GET", f"/logs?token={server._TUI_TOKEN}&tab=runs", authenticated=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/logs?tab=runs"
    set_cookie = response.headers["set-cookie"]
    assert set_cookie.startswith(f"{server.TUI_TOKEN_COOKIE}={server._TUI_TOKEN};")
    assert "HttpOnly" in set_cookie
    assert "SameSite=strict" in set_cookie
    assert "Path=/" in set_cookie


def test_query_token_redirect_cannot_leave_the_server():
    response = _request("GET", f"//attacker.invalid/?token={server._TUI_TOKEN}", authenticated=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/"


def test_invalid_query_token_is_rejected_without_cookie():
    response = _request("GET", "/?token=not-the-token", authenticated=False)

    assert response.status_code == 401
    assert "set-cookie" not in response.headers


def test_preflight_does_not_require_token():
    response = _request(
        "OPTIONS",
        "/eval/preview",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
        authenticated=False,
    )

    assert response.status_code == 200


def test_generated_token_is_long_and_random(monkeypatch):
    monkeypatch.delenv(server.TUI_TOKEN_ENV, raising=False)

    first = server._tui_access_token()
    second = server._tui_access_token()

    assert len(first) >= 32
    assert first != second


def test_token_from_environment_is_used(monkeypatch):
    token = "x" * 40
    monkeypatch.setenv(server.TUI_TOKEN_ENV, token)

    assert server._tui_access_token() == token


def test_short_token_from_environment_fails_closed(monkeypatch):
    monkeypatch.setenv(server.TUI_TOKEN_ENV, "short")

    with pytest.raises(RuntimeError, match=server.TUI_TOKEN_ENV):
        server._tui_access_token()


def test_cli_passes_token_via_environment_not_argv(monkeypatch):
    from lmms_eval.tui import cli

    monkeypatch.delenv(cli.TUI_TOKEN_ENV, raising=False)
    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, argv, env=None):
            captured["argv"] = argv
            captured["env"] = env

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cli, "check_web_built", lambda: True)
    monkeypatch.setattr(cli.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: captured.setdefault("url", url))

    assert cli.main() == 0

    token = captured["env"][cli.TUI_TOKEN_ENV]
    assert len(token) >= 32
    assert not any(token in arg for arg in captured["argv"])
    assert captured["url"] == f"http://localhost:8000/?token={token}"
    assert captured["argv"][captured["argv"].index("--host") + 1] == "127.0.0.1"
