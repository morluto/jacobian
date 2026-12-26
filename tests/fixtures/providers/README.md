# Pinned provider integration fixtures

These fixtures exercise optional mathematical backends in isolated, pinned
environments. They are integration evidence for Jacobian development, not
Harbor tasks and not agent-evaluation data.

Each container copies its executable spike from `benchmarks/tooling/providers/`.
The provider pin contains the frozen reproduction cases and dependency versions.
The corresponding boundary tests exercise parser behavior, pin binding, and
typed unavailable outcomes:

```sh
uv run pytest tests/process/providers
```

To build a single pinned environment for manual investigation, use its Compose
fixture with the repository as the build context:

```sh
docker compose -f tests/fixtures/providers/cgal/docker-compose.yaml build
```
