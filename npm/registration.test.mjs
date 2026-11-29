import assert from "node:assert/strict";
import test from "node:test";
import TOML from "@iarna/toml";

import registration from "./lib/registration.cjs";

const { planRegistration } = registration;
const runtime = { command: "npx", args: ["--yes", "jacobian@1.2.3", "mcp", "--managed-by-setup"] };

function* permutations(entries) {
  if (entries.length === 0) yield [];
  for (const [index, item] of entries.entries()) {
    const rest = entries.filter((_, position) => position !== index);
    for (const tail of permutations(rest)) yield [item, ...tail];
  }
}

test("all JSONC registration field orders preserve the original document", () => {
  for (const [client, entry] of [
    [{ kind: "json", section: "mcpServers" }, runtime],
    [{ kind: "opencode", section: "mcp" }, { type: "local", command: [runtime.command, ...runtime.args], cwd: ".", enabled: true }],
  ]) {
    for (const order of permutations(Object.entries(entry))) {
      const fields = order.map(([key, value]) => JSON.stringify(key) + ":" + JSON.stringify(value));
      const source = '{"' + client.section + '":{"jacobian":{\n// keep my comment\n' + fields.join(",\n") + ',}}}';
      const plan = planRegistration(client, "client.jsonc", source, runtime);
      assert.deepEqual(plan, { action: "already current", updated: null });
    }
    const changed = { ...entry, command: Array.isArray(entry.command) ? entry.command.toReversed() : "uv" };
    const stale = JSON.stringify({ [client.section]: { jacobian: changed } });
    assert.equal(planRegistration(client, "client.jsonc", stale, runtime).action, "update");
  }
});

test("updating a Codex table preserves trailing comments and applying it twice is idempotent", () => {
  const client = { kind: "toml" };
  for (const eol of ["\n", "\r\n"]) {
    for (const marker of ["", "# Managed by Jacobian setup." + eol]) {
      for (const body of ["", "command = 'old'" + eol]) {
        for (const neighbor of ["", "[mcp_servers.docs]" + eol + "command = 'docs'" + eol]) {
          const suffix = "# Keep this comment." + eol + neighbor;
          const source = marker + "[mcp_servers.jacobian]" + eol + body + suffix;
          const first = planRegistration(client, "config.toml", source, runtime);
          assert.equal(first.action, "update");
          assert.ok(first.updated.endsWith(suffix));
          const servers = TOML.parse(first.updated).mcp_servers;
          assert.deepEqual(servers.jacobian, { ...runtime, startup_timeout_sec: 120 });
          if (neighbor) assert.equal(servers.docs.command, "docs");
          assert.deepEqual(planRegistration(client, "config.toml", first.updated, runtime),
            { action: "already current", updated: null });
        }
      }
    }
  }
});
