# Deploy the remote MCP server

[Documentation home](../index.md)

Deploy Jacobian as one immutable Python service artifact. The application owns
mathematical execution and health reporting; the deployment platform owns
provisioning, configuration, rollout, rollback, TLS, process supervision, and
persistence. The checked-in files under `deploy/` are examples for those
platform boundaries.

## Build an immutable artifact

Select an exact release or revision, install its locked Python environment, and
record the artifact digest in the deployment system. Do not update a live
checkout in place.

```sh
git clone https://github.com/morluto/jacobian.git
cd jacobian
git checkout <exact-release-or-revision>
uv sync --locked
```

The service command is `uv run jacobian-remote-mcp`. A container or another
immutable packaging system may wrap that command; rollout and rollback remain
the operator's responsibility.

## Configure authentication

Remote serving fails closed unless either `--auth-tokens-file` or the explicit
development-only `--allow-anonymous` option is supplied. Store the token file
outside the artifact and mount it as a secret:

```json
{
  "tokens": [
    {
      "tenant_id": "research-team-a",
      "token": "replace-with-at-least-32-random-characters",
      "scopes": ["jacobian:use"]
    }
  ]
}
```

The authenticated subject is attached to the current request as authorization
context.

## Start Streamable HTTP

```sh
uv run jacobian-remote-mcp \
  --transport streamable-http \
  --host 127.0.0.1 \
  --port 8000 \
  --path /mcp \
  --auth-tokens-file /run/secrets/jacobian-tokens.json \
  --public-base-url https://math-tools.example.org
```

Put a TLS-terminating reverse proxy in front of the bound address. The public
URL must route `/mcp` without stripping the path. For a disposable local
transport test, use `--allow-anonymous`; never expose that mode as an
authenticated service. Streamable HTTP is stateless by default. Use
`--stateful-http` only when the deployment deliberately provides stateful
session handling.

## Observe discovery demand

Each admitted `math.find` match request writes a bounded correlation identifier
at INFO as `math.find query_hash=<16 hex characters>`. The value is the first
16 hexadecimal characters of an HMAC-SHA-256 digest of the UTF-8 mathematical
need, keyed by a random process-local secret. Identical needs produce the same
identifier only within that process; identifiers change after a restart and
can differ across replicas. The key and need are not written. Inspection
requests and `math.run` payloads are not included. Use the identifier to
correlate discovery demand within one process. Treat it as operator-correlation
data when choosing access controls and retention; it does not contain the
query text.

## Install the example service files

[`deploy/systemd/jacobian-mcp.service`](../../deploy/systemd/jacobian-mcp.service)
and [`deploy/caddy/Caddyfile`](../../deploy/caddy/Caddyfile) are reviewable
templates. Adapt and install them through the deployment system rather than a
Jacobian-owned installer. Keep authentication secrets out of unit files and
source control.

## Example: deploy on Floo

[Floo](https://getfloo.com) is a managed hosting platform that runs web
apps in production, with TLS, secrets and environment variables, logs,
and rollout and rollback managed through its MCP server and API. It can
take the deployment-platform side of the boundary above, so no systemd
unit or Caddy reverse proxy is needed. Streamable HTTP is stateless by
default, so the service needs no persistence on Floo either.

Deploy the repository's `Dockerfile` at a pinned release or revision as
the immutable artifact. The image already installs the Singular and
QEPCAD system backends and the locked Python environment, which a plain
source deploy would miss. An agent connected to Floo's MCP server
(`https://api.getfloo.com/mcp`, authenticated with a `FLOO_KEY` API key)
can create the app and drive the deploy; see the
[Floo MCP guide](https://getfloo.com/docs/guides/mcp).

Configure the app as follows:

- Start command: `sh deploy/floo/start.sh`
  ([`deploy/floo/start.sh`](../../deploy/floo/start.sh)). It binds
  `0.0.0.0:$PORT` (default 8000) and serves `/mcp`, so Floo's TLS
  termination routes the public URL to it without stripping the path.
- Secret `JACOBIAN_AUTH_TOKENS_JSON`: the full contents of the auth
  tokens file from [Configure authentication](#configure-authentication).
  The remote host only accepts `--auth-tokens-file`, so the start script
  materializes the secret into a private temporary file at startup.
  Never commit a real token file; rotate tokens by updating the secret
  and redeploying.
- Environment variable `JACOBIAN_PUBLIC_BASE_URL`: the public HTTPS base
  URL Floo assigns to the app, or its custom domain, without `/mcp`. If
  the URL is only known after the first deploy, set it then and redeploy
  so the advertised issuer and resource URLs match the public endpoint.

Do not use `--allow-anonymous` on Floo: the endpoint is public, so the
token file is the only authentication boundary.

## Health checks and rollout

Run `uv run python -m deploy.smoke_remote <url>` against the private listener
and public endpoint before directing traffic to the new artifact. The probe
implementation lives in [`deploy/`](../../deploy/). It validates discovery
against the checkout's current typed response model and requires the text and
structured MCP projections to agree. Roll back by selecting the previous
immutable artifact and rerunning the probe.

When moving hosts, provision the same pinned artifact, transfer operator-owned
configuration and secrets, run the probes, and move traffic.
