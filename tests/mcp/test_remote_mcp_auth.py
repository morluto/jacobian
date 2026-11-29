"""Remote MCP token, scope, and CLI configuration boundary tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from jacobian.mcp.remote import (
    StaticTokenGrant,
    StaticTokenVerifier,
    _resolve_tenant,
    load_static_token_file,
)


def test_static_tokens_bind_distinct_authenticated_subjects() -> None:
    verifier = StaticTokenVerifier(
        (
            StaticTokenGrant(tenant_id="alpha", token="a" * 32),
            StaticTokenGrant(tenant_id="beta", token="b" * 32),
        )
    )

    alpha = asyncio.run(verifier.verify_token("a" * 32))
    beta = asyncio.run(verifier.verify_token("b" * 32))
    unknown = asyncio.run(verifier.verify_token("c" * 32))
    empty = asyncio.run(verifier.verify_token(""))
    oversized = asyncio.run(verifier.verify_token("c" * 4096))

    assert alpha is not None and alpha.subject == "alpha"
    assert beta is not None and beta.subject == "beta"
    assert unknown is None
    assert empty is None
    assert oversized is None


def test_remote_configuration_errors_name_the_rule_and_recovery(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"tenant_id must start with a letter or digit",
    ):
        StaticTokenGrant(tenant_id="bad subject", token="a" * 32)

    with pytest.raises(
        PermissionError,
        match="Authenticate with a configured bearer token and retry",
    ):
        _resolve_tenant(None, allow_anonymous=False, anonymous_tenant_id="anonymous")
    with pytest.raises(
        PermissionError,
        match="Check the server token configuration",
    ):
        _resolve_tenant(
            "bad subject", allow_anonymous=False, anonymous_tenant_id="anonymous"
        )

    missing = tmp_path / "missing-tokens.json"
    with pytest.raises(
        ValueError,
        match="Check that the file exists, is readable, and contains valid JSON",
    ):
        load_static_token_file(missing)

    token_file = tmp_path / "invalid-tokens.json"
    token_file.write_bytes(b"\xff\xfe")
    with pytest.raises(
        ValueError,
        match="Check that the file exists, is readable, and contains valid JSON",
    ):
        load_static_token_file(token_file)

    token_file.write_text(
        json.dumps(
            {
                "tokens": [
                    {
                        "tenant_id": "alpha",
                        "token": "a" * 32,
                        "unexpected": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="unsupported field 'unexpected' in token grant 1",
    ):
        load_static_token_file(token_file)

    invalid_records = [
        ("not-an-object", "token grant 1 must be a JSON object"),
        (
            {"tenant_id": 1, "token": "a" * 32},
            "tenant_id in token grant 1 must be a string",
        ),
        (
            {"tenant_id": "alpha", "token": 1},
            "token in token grant 1 must be a string",
        ),
        (
            {"tenant_id": "alpha", "token": "a" * 32, "scopes": [1]},
            "scopes in token grant 1 must be an array of non-empty strings",
        ),
    ]
    for record, expected in invalid_records:
        token_file.write_text(
            json.dumps({"tokens": [record]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=expected):
            load_static_token_file(token_file)

    token_file.write_text(
        json.dumps(
            {
                "tokens": [
                    {"tenant_id": "alpha", "token": "a" * 32},
                    {"tenant_id": "beta", "token": "short"},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="token grant 2: remote bearer tokens must contain at least 32 characters",
    ):
        load_static_token_file(token_file)


def test_token_file_is_strict_and_remote_cli_fails_closed(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "tokens.json"
    token_file.write_text(
        json.dumps(
            {
                "tokens": [
                    {
                        "tenant_id": "alpha",
                        "token": "a" * 32,
                        "scopes": ["jacobian:use"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_static_token_file(token_file)[0].tenant_id == "alpha"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "jacobian.mcp.remote_cli",
            "--transport",
            "streamable-http",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode != 0
    assert "requires --auth-tokens-file" in completed.stderr

    named_without_anonymous = subprocess.run(
        [
            sys.executable,
            "-m",
            "jacobian.mcp.remote_cli",
            "--transport",
            "streamable-http",
            "--anonymous-tenant-id",
            "test-endpoint-a",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert named_without_anonymous.returncode != 0
    assert "--anonymous-tenant-id requires --allow-anonymous" in (
        named_without_anonymous.stderr
    )

    conflicting_auth = subprocess.run(
        [
            sys.executable,
            "-m",
            "jacobian.mcp.remote_cli",
            "--transport",
            "streamable-http",
            "--allow-anonymous",
            "--auth-tokens-file",
            str(token_file),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert conflicting_auth.returncode != 0
    assert "mutually exclusive" in conflicting_auth.stderr


def test_remote_cli_uses_stateless_http_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.mcp import remote, remote_cli

    calls: list[dict[str, object]] = []

    class _Server:
        def run(self, _transport: str, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(remote, "create_remote_server", lambda **_kwargs: _Server())
    monkeypatch.setattr(
        sys,
        "argv",
        ["jacobian-remote-mcp", "--allow-anonymous"],
    )
    remote_cli.main()
    assert calls == [
        {
            "host": "127.0.0.1",
            "port": 8000,
            "streamable_http_path": "/mcp",
            "stateless_http": True,
        }
    ]

    calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        ["jacobian-remote-mcp", "--allow-anonymous", "--stateful-http"],
    )
    remote_cli.main()
    assert calls[0]["stateless_http"] is False


@pytest.mark.parametrize("address_type", [IPv4Address, IPv6Address])
def test_default_public_urls_roundtrip_the_bind_address_and_port(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    address_type: type[IPv4Address] | type[IPv6Address],
) -> None:
    from mcp.server.auth.settings import AuthSettings

    from jacobian.mcp import remote, remote_cli

    captured: dict[str, object] = {}

    class Server:
        def run(self, _transport: str, **kwargs: object) -> None:
            captured.update(kwargs)

    def create_server(**kwargs: object) -> Server:
        captured.update(kwargs)
        return Server()

    monkeypatch.setattr(remote, "create_remote_server", create_server)
    token_file = tmp_path / "tokens.json"
    token_file.write_text(
        json.dumps({"tokens": [{"tenant_id": "alpha", "token": "a" * 32}]}),
        encoding="utf-8",
    )

    width = address_type(0).max_prefixlen
    loopback = "127.0.0.1" if address_type is IPv4Address else "::1"
    addresses = [address_type(loopback), address_type(0), address_type(2**width - 1)]
    addresses.extend(address_type(1 << bit) for bit in range(width))
    for index, address in enumerate(addresses):
        host = address.exploded if index % 2 else address.compressed
        port = (8000, 80, 1, 65535)[index % 4]
        args = [
            "jacobian-remote-mcp",
            "--host",
            host,
            "--auth-tokens-file",
            str(token_file),
        ]
        if port != 8000:
            args.extend(("--port", str(port)))
        monkeypatch.setattr(sys, "argv", args)
        captured.clear()
        remote_cli.main()
        assert (captured["host"], captured["port"]) == (host, port)
        auth = captured["auth"]
        assert isinstance(auth, AuthSettings)
        for url, path in ((auth.issuer_url, "/"), (auth.resource_server_url, "/mcp")):
            parsed = urlsplit(str(url))
            assert (parsed.scheme, parsed.path) == ("http", path)
            assert (
                parsed.hostname is not None and ip_address(parsed.hostname) == address
            )
            assert (80 if parsed.port is None else parsed.port) == port
