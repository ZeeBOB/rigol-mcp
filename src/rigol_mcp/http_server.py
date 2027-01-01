"""Streamable HTTP transport, designed to sit behind Cloudflare Tunnel and Access.

Cloudflare Access signs every request it lets through. This module checks that signature
again, so a request that reaches the container by another route is still refused. Startup
fails if authentication is not configured, unless the server only listens on loopback.
"""

import ipaddress
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import anyio
import jwt
import uvicorn
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from rigol_mcp import scpi

logger = logging.getLogger(__name__)

MCP_PATH = "/mcp"
HEALTH_PATH = "/healthz"
ACCESS_HEADER = b"cf-access-jwt-assertion"
_SCREENSHOT_NAME = r"screenshot_\d{8}_\d{6}_\d{6}\.png"
_CAPTURE_NAME = r"(?:capture|waveform)_[0-9a-f]{32}\.(?:txt|bin|csv|json)"
_FILE_PATTERN = re.compile(rf"(?<![\w.-])(?:{_SCREENSHOT_NAME}|{_CAPTURE_NAME})(?![\w.-])")
_HOSTNAME = re.compile(r"(?=.{1,253}$)[a-z0-9-]+(\.[a-z0-9-]+)+")
_MAX_LINKS = 8


@dataclass(frozen=True)
class HttpConfig:
    host: str
    port: int
    public_host: str | None
    team_domain: str | None
    audience: str | None
    allowed_emails: frozenset[str]
    max_acquire_s: float
    auth_disabled: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "HttpConfig":
        env = os.environ if env is None else env

        def value(name: str) -> str:
            return env.get(name, "").strip()

        host = value("RIGOL_HTTP_HOST") or "127.0.0.1"
        port = int(value("RIGOL_HTTP_PORT") or 8000)
        if not 1 <= port <= 65535:
            raise ValueError("RIGOL_HTTP_PORT must be 1..65535")
        max_acquire_s = float(value("RIGOL_HTTP_MAX_ACQUIRE_S") or 90)
        if not 10 <= max_acquire_s <= 300:
            raise ValueError("RIGOL_HTTP_MAX_ACQUIRE_S must be 10..300")

        auth = value("RIGOL_HTTP_AUTH").lower() or "cloudflare-access"
        if auth not in {"cloudflare-access", "none"}:
            raise ValueError("RIGOL_HTTP_AUTH must be cloudflare-access or none")
        public_host = value("RIGOL_PUBLIC_HOST").lower() or None
        if public_host and not _HOSTNAME.fullmatch(public_host):
            raise ValueError("RIGOL_PUBLIC_HOST must be a bare hostname such as scope.example.com")
        if auth == "none":
            if not _is_loopback(host) or public_host:
                raise ValueError(
                    "RIGOL_HTTP_AUTH=none is for local testing: it needs a loopback "
                    "RIGOL_HTTP_HOST and no RIGOL_PUBLIC_HOST"
                )
            return cls(host, port, None, None, None, frozenset(), max_acquire_s, auth_disabled=True)

        team_domain = value("CF_ACCESS_TEAM_DOMAIN").lower().removeprefix("https://").rstrip("/")
        audience = value("CF_ACCESS_AUD")
        missing = [name for name, item in (
            ("RIGOL_PUBLIC_HOST", public_host), ("CF_ACCESS_TEAM_DOMAIN", team_domain),
            ("CF_ACCESS_AUD", audience),
        ) if not item]
        if missing:
            raise ValueError(f"HTTP mode requires {', '.join(missing)}")
        if not re.fullmatch(r"[a-z0-9-]+\.cloudflareaccess\.com", team_domain):
            raise ValueError("CF_ACCESS_TEAM_DOMAIN must look like your-team.cloudflareaccess.com")
        emails = frozenset(
            email.strip().lower() for email in value("RIGOL_ALLOWED_EMAILS").split(",") if email.strip()
        )
        return cls(host, port, public_host, team_domain, audience, emails, max_acquire_s)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class AccessVerifier:
    """Validate the JWT that Cloudflare Access adds to each request."""

    def __init__(self, config: HttpConfig, jwks_client=None):
        self._issuer = f"https://{config.team_domain}"
        self._audience = config.audience
        self._emails = config.allowed_emails
        self._jwks = jwks_client or jwt.PyJWKClient(
            f"{self._issuer}/cdn-cgi/access/certs",
            headers={"User-Agent": "rigol-mcp"}, timeout=10, lifespan=3600,
        )

    def verify(self, token: str) -> dict:
        key = self._jwks.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token, key.key, algorithms=["RS256"], audience=self._audience, issuer=self._issuer,
            leeway=30, options={"require": ["exp", "iat", "iss", "aud"]},
        )
        if self._emails and str(claims.get("email", "")).lower() not in self._emails:
            raise jwt.InvalidTokenError("Identity is not in RIGOL_ALLOWED_EMAILS")
        return claims


class AccessMiddleware:
    """Refuse every HTTP request without a valid Access token, except the health check."""

    def __init__(self, app, verifier: AccessVerifier):
        self.app = app
        self.verifier = verifier

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or (scope["type"] == "http" and scope["path"] == HEALTH_PATH):
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return  # No websocket endpoints exist.
        tokens = [value for name, value in scope["headers"] if name == ACCESS_HEADER]
        response = None
        if len(tokens) != 1:
            response = JSONResponse({"error": "Cloudflare Access token required"}, status_code=403)
        else:
            try:
                await anyio.to_thread.run_sync(self.verifier.verify, tokens[0].decode("latin-1"))
            except jwt.PyJWKClientConnectionError:
                logger.error("Could not fetch the Cloudflare Access signing keys")
                response = JSONResponse({"error": "Cannot verify access right now"}, status_code=503)
            except (jwt.PyJWTError, ValueError) as exc:
                logger.warning("Refused a request: %s", type(exc).__name__)
                response = JSONResponse({"error": "Invalid Cloudflare Access token"}, status_code=403)
        await (response or self.app)(scope, receive, send)


def _file_path(name: str) -> Path | None:
    """Resolve a generated file name; anything else, including path tricks, gives None."""
    if re.fullmatch(_SCREENSHOT_NAME, name):
        directory = Path(os.environ.get("RIGOL_SCREENSHOT_DIR", "screenshots")).resolve()
        path = directory / name
    elif re.fullmatch(_CAPTURE_NAME, name):
        directory = Path(os.environ.get("RIGOL_DATA_DIR", "captures")).resolve()
        try:
            path = scpi._capture_path(str(directory / name))
        except ValueError:
            return None
    else:
        return None
    return path if path.is_file() and not path.is_symlink() else None


def download_links(texts: list[str], public_host: str) -> list[str]:
    """Build download URLs for generated files mentioned in tool output."""
    names = dict.fromkeys(name for text in texts for name in _FILE_PATTERN.findall(text))
    return [f"https://{public_host}/files/{name}" for name in names if _file_path(name)][:_MAX_LINKS]


async def _health(request: Request) -> Response:
    return JSONResponse({"status": "ok"})


async def _download(request: Request) -> Response:
    path = _file_path(request.path_params["name"])
    if path is None:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(path, filename=path.name, content_disposition_type="attachment", headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
    })


def create_app(config: HttpConfig, verifier: AccessVerifier | None = None):
    from rigol_mcp import server as srv

    srv.configure_http(
        max_acquire_s=config.max_acquire_s,
        link_builder=partial(download_links, public_host=config.public_host) if config.public_host else None,
    )
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    origins = ["http://127.0.0.1:*", "http://localhost:*"]
    if config.public_host:
        hosts = [config.public_host]
        origins = [f"https://{config.public_host}", "https://claude.ai", "https://claude.com"]
    # Streaming responses are kept (no json_response): their keepalive pings stop Cloudflare
    # from closing a long tool call. Stateless requests let clients survive a restart.
    app = srv.server.streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins),
        custom_starlette_routes=[
            Route(HEALTH_PATH, _health, methods=["GET"]),
            Route("/files/{name}", _download, methods=["GET"]),
        ],
    )
    if config.auth_disabled:
        logger.warning("HTTP authentication is disabled; listening on loopback only")
        return app
    return AccessMiddleware(app, verifier or AccessVerifier(config))


def run_http() -> None:
    logging.basicConfig(level=logging.INFO)
    try:
        config = HttpConfig.from_env()
    except ValueError as exc:
        raise SystemExit(f"rigol-mcp: {exc}") from None
    # One process only: the instrument lock and confirmation tokens live in memory.
    uvicorn.run(create_app(config), host=config.host, port=config.port, workers=1,
                access_log=False, server_header=False, timeout_graceful_shutdown=10)
