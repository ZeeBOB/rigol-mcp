"""HTTP transport tests: real sockets and signed tokens, no instrument or internet."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import httpx2
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

import rigol_mcp.server as srv
from rigol_mcp import scpi
from rigol_mcp.http_server import AccessVerifier, HttpConfig, create_app
from tests.conftest import FakeScope

HOST = "scope.example.com"
ENV = {"RIGOL_PUBLIC_HOST": HOST, "CF_ACCESS_TEAM_DOMAIN": "team.cloudflareaccess.com",
       "CF_ACCESS_AUD": "app-aud", "RIGOL_ALLOWED_EMAILS": "me@example.com"}
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def token(key=KEY, algorithm="RS256", **overrides):
    now = int(time.time())
    claims = {"iss": "https://team.cloudflareaccess.com", "aud": ["app-aud"], "iat": now,
              "exp": now + 300, "email": "Me@example.com", **overrides}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm=algorithm)


def headers(value=None, host=HOST):
    return {"Host": host, "Cf-Access-Jwt-Assertion": value or token()}


@asynccontextmanager
async def serve():
    config = HttpConfig.from_env(ENV)
    jwks = SimpleNamespace(get_signing_key_from_jwt=lambda _: SimpleNamespace(key=KEY.public_key()))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(create_app(config, AccessVerifier(config, jwks)),
                                               log_level="warning"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            await asyncio.sleep(0.01)
        try:
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


@asynccontextmanager
async def mcp_client(url, mode="auto"):
    async with httpx2.AsyncClient(headers=headers(), timeout=30) as http:
        async with Client(streamable_http_client(f"{url}/mcp", http_client=http), mode=mode) as client:
            yield client


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_mcp_over_http(mode):
    async with serve() as url, mcp_client(url, mode) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert len(tools) == 46
        timeout = tools["acquire_and_capture"].input_schema["properties"]["timeout_s"]
        assert timeout["maximum"] == 90
        result = await client.call_tool("scpi_catalog", {"subsystem": "acquire"})
        assert not result.is_error
        assert (await client.call_tool(
            "acquire_and_capture", {"channels": ["CHAN1"], "timeout_s": 91})).is_error


@pytest.mark.parametrize("bad", [
    {}, {"Cf-Access-Jwt-Assertion": "junk"},
    {"Cf-Access-Jwt-Assertion": token(OTHER_KEY)},
    {"Cf-Access-Jwt-Assertion": token("s" * 32, "HS256")},
    {"Cf-Access-Jwt-Assertion": token(None, "none")},
    {"Cf-Access-Jwt-Assertion": token(aud=["another-app"])},
    {"Cf-Access-Jwt-Assertion": token(iss="https://evil.cloudflareaccess.com")},
    {"Cf-Access-Jwt-Assertion": token(exp=int(time.time()) - 120)},
    {"Cf-Access-Jwt-Assertion": token(exp=None)},
    {"Cf-Access-Jwt-Assertion": token(email="someone@example.com")},
    {"Cf-Access-Jwt-Assertion": token(email=None)},
])
async def test_unauthenticated_requests_are_refused(bad):
    async with serve() as url, httpx2.AsyncClient(headers={"Host": HOST, **bad}) as http:
        for response in (await http.post(f"{url}/mcp", json={}), await http.get(f"{url}/files/x")):
            assert response.status_code == 403
        assert (await http.get(f"{url}/healthz")).json() == {"status": "ok"}


async def test_unknown_host_and_origin_are_refused():
    async with serve() as url, httpx2.AsyncClient() as http:
        assert (await http.post(f"{url}/mcp", json={}, headers=headers(host="evil.test"))).status_code == 421
        response = await http.post(f"{url}/mcp", json={}, headers={**headers(), "Origin": "https://evil.test"})
        assert response.status_code == 403


async def test_screenshot_download_link(monkeypatch, tmp_path):
    monkeypatch.setenv("RIGOL_SCREENSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(srv, "_POST_SCREENSHOT_DELAY", 0)
    monkeypatch.setattr(srv, "get_scope", FakeScope)
    monkeypatch.setattr(srv, "screenshot_png", lambda instrument: b"png-bytes")
    async with serve() as url, mcp_client(url) as client:
        result = await client.call_tool("screenshot", {})
        link = result.content[-1].text.splitlines()[-1]
        assert link.startswith(f"https://{HOST}/files/screenshot_")
        async with httpx2.AsyncClient(headers=headers()) as http:
            response = await http.get(link.replace(f"https://{HOST}", url))
    assert response.content == b"png-bytes"
    assert response.headers["content-disposition"].startswith("attachment")


async def test_only_generated_files_can_be_downloaded(monkeypatch, tmp_path):
    data = tmp_path / "captures"
    monkeypatch.setenv("RIGOL_DATA_DIR", str(data))
    saved = scpi._save_data(b"1,2\n", ".csv")
    (data / "secret.txt").write_text("secret")
    (tmp_path / "outside.txt").write_text("secret")
    linked = "capture_" + "a" * 32 + ".txt"
    (data / linked).symlink_to(tmp_path / "outside.txt")
    async with serve() as url, httpx2.AsyncClient(headers=headers()) as http:
        assert (await http.get(f"{url}/files/{os.path.basename(saved['path'])}")).content == b"1,2\n"
        for name in ("secret.txt", "..%2Foutside.txt", "%2Fetc%2Fpasswd", linked):
            assert (await http.get(f"{url}/files/{name}")).status_code == 404


async def test_slow_instrument_call_does_not_block_other_requests(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow(instrument, *args):
        started.set()
        release.wait(10)
        return 1.0

    monkeypatch.setattr(srv, "get_scope", FakeScope)
    monkeypatch.setattr(srv, "measure", slow)
    async with serve() as url, mcp_client(url) as client, httpx2.AsyncClient() as http:
        call = asyncio.create_task(client.call_tool("measure", {"channel": "CHAN1", "item": "VPP"}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert (await http.get(f"{url}/healthz", timeout=2)).status_code == 200
            assert not call.done()
        finally:
            release.set()
        assert not (await call).is_error


async def test_tool_calls_never_overlap(monkeypatch):
    active = peak = 0

    async def fake_tool(name, arguments):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return []

    monkeypatch.setattr(srv, "call_tool", fake_tool)
    async with serve() as url, mcp_client(url) as one, mcp_client(url) as two:
        await asyncio.gather(*(client.call_tool("stop", {}) for client in (one, two) for _ in range(3)))
    assert peak == 1


async def test_cancelled_call_keeps_the_lock_until_the_instrument_is_idle(monkeypatch):
    finished = threading.Event()
    monkeypatch.setattr(srv, "get_scope", FakeScope)

    def slow(instrument):
        time.sleep(0.3)
        finished.set()

    with anyio.move_on_after(0.05):
        await srv._call(slow)
    assert finished.is_set()
    assert not srv._scope_lock.locked()


@pytest.mark.parametrize("change, message", [
    ({"CF_ACCESS_AUD": ""}, "CF_ACCESS_AUD"),
    ({"CF_ACCESS_TEAM_DOMAIN": "evil.example.com"}, "CF_ACCESS_TEAM_DOMAIN"),
    ({"RIGOL_PUBLIC_HOST": "https://scope.example.com/mcp"}, "RIGOL_PUBLIC_HOST"),
    ({"RIGOL_HTTP_AUTH": "off"}, "RIGOL_HTTP_AUTH"),
    ({"RIGOL_HTTP_AUTH": "none"}, "loopback"),
    ({"RIGOL_HTTP_AUTH": "none", "RIGOL_PUBLIC_HOST": "", "RIGOL_HTTP_HOST": "0.0.0.0"}, "loopback"),
    ({"RIGOL_HTTP_MAX_ACQUIRE_S": "301"}, "RIGOL_HTTP_MAX_ACQUIRE_S"),
])
def test_unsafe_configuration_is_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        HttpConfig.from_env({**ENV, **change})


def test_command_refuses_to_start_without_authentication():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RIGOL_", "CF_"))}
    result = subprocess.run([sys.executable, "-m", "rigol_mcp.server", "--http"], timeout=30,
                            env={**env, "PYTHON_DOTENV_DISABLED": "1"}, capture_output=True, text=True)
    assert result.returncode != 0
    assert "HTTP mode requires" in result.stderr


async def test_stdio_mode_keeps_its_limits_and_adds_no_links():
    tools = {tool.name: tool for tool in await srv.list_tools()}
    assert tools["acquire_and_capture"].input_schema["properties"]["timeout_s"]["maximum"] == 300
    assert srv._link_builder is None
    assert json.dumps(tools["acquire_and_capture"].input_schema)
