#!/bin/sh
# Start command for hosting jacobian-remote-mcp on Floo.
#
# Floo injects secrets as environment variables, while the remote host
# only accepts an auth tokens file. Materialize the secret JSON into a
# private temporary file at startup; never commit a real token file.
#
# Required environment:
#   JACOBIAN_AUTH_TOKENS_JSON  contents of the tokens file (see
#                              docs/how-to/deploy-remote-mcp.md), stored
#                              as a Floo secret
#   JACOBIAN_PUBLIC_BASE_URL   public HTTPS base URL Floo assigns to the
#                              app (or its custom domain), no trailing /mcp
# Optional environment:
#   PORT                       port to bind (default 8000)
set -eu

: "${JACOBIAN_AUTH_TOKENS_JSON:?set JACOBIAN_AUTH_TOKENS_JSON as a Floo secret}"
: "${JACOBIAN_PUBLIC_BASE_URL:?set JACOBIAN_PUBLIC_BASE_URL to the public app URL}"

umask 077
tokens_file="$(mktemp /tmp/jacobian-tokens.XXXXXX.json)"
printf '%s' "$JACOBIAN_AUTH_TOKENS_JSON" >"$tokens_file"

exec uv run --no-sync jacobian-remote-mcp \
  --transport streamable-http \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --path /mcp \
  --auth-tokens-file "$tokens_file" \
  --public-base-url "$JACOBIAN_PUBLIC_BASE_URL"
