"use strict";

const { spawnSync } = require("node:child_process");
const { randomBytes } = require("node:crypto");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { planRegistration } = require("./registration.cjs");
const { SetupError } = require("./setup-error.cjs");

const MANAGED_SETUP_ARGUMENT = "--managed-by-setup";
const SKILL_MARKER = "<!-- Managed by Jacobian setup. -->";
const SKILL_NAME = "jacobian-math";
const BUNDLED_SKILL_PATH = path.join(__dirname, "..", "skill", SKILL_NAME, "SKILL.md");
const MAX_CONFIG_BYTES = 8 * 1024 * 1024;

const CLIENTS = [
  {
    id: "claude",
    displayName: "Claude Code",
    kind: "json",
    section: "mcpServers",
    root: claudeConfigDirectory,
    paths: [".claude.json"],
    skillRoot: (home) => claudeConfigDirectory() ?? path.join(home, ".claude"),
    skillPath: "skills/jacobian-math/SKILL.md",
    detected: (home) => {
      const configured = claudeConfigDirectory();
      if (configured) return exists(configured);
      return [".claude", ".claude.json"].some((entry) => exists(path.join(home, entry)));
    },
  },
  {
    id: "opencode",
    displayName: "OpenCode",
    kind: "opencode",
    section: "mcp",
    paths: [
      ".config/opencode/opencode.json",
      ".config/opencode/opencode.jsonc",
      ".config/opencode/.opencode.json",
      ".config/opencode/.opencode.jsonc",
    ],
    skillPath: ".agents/skills/jacobian-math/SKILL.md",
    detected: (home) => exists(path.join(home, ".config/opencode")),
  },
  {
    id: "codex",
    displayName: "Codex",
    kind: "toml",
    paths: [".codex/config.toml"],
    skillPath: ".agents/skills/jacobian-math/SKILL.md",
    detected: (home) => exists(path.join(home, ".codex")),
  },
  {
    id: "cursor",
    displayName: "Cursor",
    kind: "json",
    section: "mcpServers",
    paths: [".cursor/mcp.json"],
    skillPath: ".cursor/skills/jacobian-math/SKILL.md",
    detected: (home) => exists(path.join(home, ".cursor")),
  },
  {
    id: "gemini",
    displayName: "Gemini CLI",
    kind: "json",
    section: "mcpServers",
    paths: [".gemini/settings.json"],
    skillPath: ".gemini/skills/jacobian-math/SKILL.md",
    detected: (home) => exists(path.join(home, ".gemini")),
  },
  {
    id: "antigravity",
    displayName: "Antigravity",
    kind: "json",
    section: "mcpServers",
    paths: [".gemini/config/mcp_config.json"],
    skillPath: ".agent/skills/jacobian-math/SKILL.md",
    detected: (home) =>
      [".gemini/antigravity", ".agent"].some((entry) => exists(path.join(home, entry))),
  },
];

// Claude Code keeps .claude.json and its skills under CLAUDE_CONFIG_DIR when set.
function claudeConfigDirectory() {
  const configured = process.env.CLAUDE_CONFIG_DIR;
  return configured ? path.resolve(configured) : null;
}

function exists(candidate) {
  try {
    return require("node:fs").existsSync(candidate);
  } catch {
    return false;
  }
}

function setupHelp(command = "setup") {
  const action = command === "upgrade" ? "update" : "configure";
  return `Jacobian ${command} — ${action} MCP clients with an exact Jacobian release.

Usage:
  jacobian ${command} [options]

Options:
  --claude, --opencode, --codex, --cursor, --gemini, --antigravity
                         Select one or more clients.
  --all                  Select every supported client.
  --dry-run              Print the resolved plan without changing files.
  --yes                  Apply an explicit selection without prompting.
  --force                Replace an existing unmanaged Jacobian skill.
  --json                 Emit the resolved report as JSON (requires explicit selection).
  -h, --help             Show this help.

This command never installs Node.js, uv, Python, or an MCP client. It writes the
selected client configuration entries and the Jacobian skill, both from the
exact npm version that performed setup.\n`;
}

function parseArgs(args) {
  const result = {
    clients: [],
    all: false,
    dryRun: false,
    yes: false,
    force: false,
    json: false,
    help: false,
  };
  const clientIds = new Set(CLIENTS.map((client) => client.id));
  for (const argument of args) {
    if (argument === "--all") result.all = true;
    else if (argument === "--dry-run") result.dryRun = true;
    else if (argument === "--yes" || argument === "-y") result.yes = true;
    else if (argument === "--force") result.force = true;
    else if (argument === "--json") result.json = true;
    else if (argument === "--help" || argument === "-h") result.help = true;
    else if (argument.startsWith("--") && clientIds.has(argument.slice(2))) {
      result.clients.push(argument.slice(2));
    } else {
      throw new SetupError(`unknown setup option: ${argument}`);
    }
  }
  if (result.all && result.clients.length > 0) {
    throw new SetupError("--all cannot be combined with individual client flags");
  }
  result.clients = [...new Set(result.clients)];
  return result;
}

function homeDirectory() {
  const home = process.env.HOME || process.env.USERPROFILE || os.homedir();
  if (!path.isAbsolute(home)) throw new SetupError("could not determine an absolute home directory");
  return path.resolve(home);
}

function isInteractive() {
  return Boolean(process.stdin.isTTY && process.stdout.isTTY && process.stderr.isTTY);
}

function detectClients(home) {
  return new Set(CLIENTS.filter((client) => client.detected(home)).map((client) => client.id));
}

function choosePath(client, home) {
  const root = (client.root && client.root(home)) || home;
  const candidates = client.paths.map((relative) => path.join(root, relative));
  return candidates.find((candidate) => exists(candidate)) || candidates[0];
}

function launcher(version) {
  return {
    command: "npx",
    args: ["--yes", `jacobian@${version}`, "mcp", MANAGED_SETUP_ARGUMENT],
  };
}

async function resolveFilePath(filePath) {
  const entry = await fs.lstat(filePath).catch((error) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
  if (!entry) {
    const parent = path.dirname(filePath);
    if (parent === filePath) return filePath;
    return path.join(await resolveFilePath(parent), path.basename(filePath));
  }
  try {
    return await fs.realpath(filePath);
  } catch (error) {
    if (error.code === "ENOENT" && entry.isSymbolicLink()) {
      throw new SetupError(`configuration symbolic link has a missing target: ${filePath}`);
    }
    throw error;
  }
}

async function readOptional(filePath) {
  try {
    const selectedPath = await resolveFilePath(filePath);
    const stat = await fs.stat(selectedPath);
    if (!stat.isFile()) throw new SetupError(`configuration path is not a regular file: ${filePath}`);
    if (stat.size > MAX_CONFIG_BYTES) {
      throw new SetupError(`refusing to read configuration above ${MAX_CONFIG_BYTES} bytes: ${filePath}`);
    }
    return await fs.readFile(selectedPath, "utf8");
  } catch (error) {
    if (error && error.code === "ENOENT") return null;
    throw error;
  }
}

function assertUvAvailable() {
  // Probe the executable the carrier launches, including its documented override.
  const override = process.env.JACOBIAN_UV_BIN;
  const result = spawnSync(override || "uvx", ["--version"], { stdio: "ignore" });
  if (result.error || result.status !== 0) {
    if (override) {
      throw new SetupError(
        `JACOBIAN_UV_BIN does not run: ${override}. Fix it or unset it, then rerun setup; no configuration was changed.`,
      );
    }
    throw new SetupError(
      "Jacobian requires uvx on PATH (or JACOBIAN_UV_BIN) before MCP clients can start. Install uv, then rerun setup; no configuration was changed.",
    );
  }
}

async function buildPlan(clientIds, home, version, force) {
  const detected = detectClients(home);
  const runtime = launcher(version);
  const plan = [];
  const skillSource = await fs.readFile(BUNDLED_SKILL_PATH, "utf8");
  const skillPlans = new Map();
  for (const clientId of clientIds) {
    const client = CLIENTS.find((candidate) => candidate.id === clientId);
    const filePath = choosePath(client, home);
    const original = await readOptional(filePath);
    const change = planRegistration(client, filePath, original, runtime);
    const skillPath = path.join(client.skillRoot ? client.skillRoot(home) : home, client.skillPath);
    let skill = skillPlans.get(skillPath);
    if (!skill) {
      const skillOriginal = await readOptional(skillPath);
      if (skillOriginal !== null && !skillOriginal.includes(SKILL_MARKER) && !force) {
        throw new SetupError(
          `refusing to replace an unmanaged Jacobian skill at ${skillPath}; review it, then retry with --force`,
        );
      }
      skill = {
        path: skillPath,
        original: skillOriginal,
        updated: skillOriginal === skillSource ? null : skillSource,
        action: skillOriginal === skillSource ? "already current" : skillOriginal === null ? "create" : "update",
      };
      skillPlans.set(skillPath, skill);
    }
    plan.push({
      client,
      path: filePath,
      original,
      ...change,
      detected: detected.has(client.id),
      skill,
    });
  }
  return { plan, runtime, detected, changes: await plannedChanges(plan) };
}

async function writeAtomic(selectedPath, content) {
  await fs.mkdir(path.dirname(selectedPath), { recursive: true });
  const originalMode = await fs.stat(selectedPath).then(
    (stat) => stat.mode & 0o777,
    (error) => {
      if (error.code === "ENOENT") return null;
      throw error;
    },
  );
  const temporary = `${selectedPath}.jacobian-${process.pid}-${randomBytes(6).toString("hex")}.tmp`;
  const temporaryFile = await fs.open(temporary, "wx", originalMode ?? 0o600);
  try {
    try {
      await temporaryFile.writeFile(content, "utf8");
      if (originalMode !== null) await temporaryFile.chmod(originalMode);
    } finally {
      await temporaryFile.close();
    }
    await fs.rename(temporary, selectedPath);
  } finally {
    await fs.unlink(temporary).catch((error) => {
      if (error.code !== "ENOENT") throw error;
    });
  }
}

async function restoreExclusive(saved, destination) {
  try {
    await fs.link(saved, destination);
  } catch (error) {
    if (!["ENOTSUP", "EOPNOTSUPP", "ENOSYS", "EPERM", "EXDEV"].includes(error.code)) throw error;
    const stat = await fs.lstat(saved);
    if (stat.isSymbolicLink()) {
      await fs.symlink(await fs.readlink(saved), destination);
    } else if (stat.isFile()) {
      await fs.copyFile(saved, destination, fs.constants.COPYFILE_EXCL);
    } else {
      throw error;
    }
  }
}

async function restore(entry) {
  const current = await readOptional(entry.path);
  if (current === entry.original) return;
  if (current !== entry.updated) throw new SetupError("changed since setup wrote it");

  // Capture the actual directory entry. Install a replacement only if that
  // name is still free, leaving any concurrent save at its chosen path.
  const directory = await fs.mkdtemp(`${entry.path}.jacobian-rollback-`);
  const displaced = path.join(directory, "displaced");
  let preserve = false;
  try {
    await fs.rename(entry.path, displaced);
    preserve = true;
    const stat = await fs.lstat(displaced);
    if (!stat.isFile() || await readOptional(displaced) !== entry.updated) {
      await restoreExclusive(displaced, entry.path);
      preserve = false;
      throw new SetupError("changed since setup wrote it");
    }
    if (entry.original !== null) {
      const original = path.join(directory, "original");
      await fs.writeFile(original, entry.original, { flag: "wx", mode: 0o600 });
      await fs.chmod(original, stat.mode & 0o777);
      await restoreExclusive(original, entry.path);
    }
    preserve = false;
  } catch (error) {
    if (preserve) throw new SetupError(`${error.message}; recovery files: ${directory}`);
    throw error;
  } finally {
    if (!preserve) await fs.rm(directory, { recursive: true, force: true });
  }
}

async function plannedChanges(plan) {
  const changes = new Map();
  for (const entry of plan) {
    for (const change of [entry, entry.skill]) {
      const selectedPath = await resolveFilePath(change.path);
      const previous = changes.get(selectedPath);
      if (previous) {
        if (previous.original !== change.original || previous.updated !== change.updated) {
          throw new SetupError(`selected setup entries propose conflicting changes to ${selectedPath}`);
        }
        previous.paths.add(change.path);
        continue;
      }
      if (change.updated !== null && Buffer.byteLength(change.updated, "utf8") > MAX_CONFIG_BYTES) {
        throw new SetupError(`refusing to write configuration above ${MAX_CONFIG_BYTES} bytes: ${selectedPath}`);
      }
      changes.set(selectedPath, { path: selectedPath, paths: new Set([change.path]), original: change.original, updated: change.updated });
    }
  }
  return [...changes.values()];
}

async function verifyClientPaths(changes) {
  for (const change of changes) {
    for (const clientPath of change.paths) {
      if (await resolveFilePath(clientPath) !== change.path) {
        throw new SetupError(`configuration changed after preflight: ${clientPath}`);
      }
    }
  }
}

async function applyPlan(changes) {
  const applied = [];
  await verifyClientPaths(changes);
  try {
    for (const entry of changes) {
      if (entry.updated === null) continue;
      const current = await readOptional(entry.path);
      if (current !== entry.original) {
        throw new SetupError(`configuration changed after preflight: ${entry.path}`);
      }
      await writeAtomic(entry.path, entry.updated);
      applied.push(entry);
    }
    await verifyClientPaths(changes);
    for (const entry of changes) {
      if ((await readOptional(entry.path)) !== (entry.updated ?? entry.original)) {
        throw new SetupError(`could not verify configuration after write: ${entry.path}`);
      }
    }
  } catch (error) {
    const rollbackErrors = [];
    for (const entry of applied.reverse()) {
      try {
        await restore(entry);
      } catch (rollbackError) {
        rollbackErrors.push(`${entry.path}: ${rollbackError.message}`);
      }
    }
    if (rollbackErrors.length > 0) {
      throw new SetupError(`${error.message}; rollback requires recovery: ${rollbackErrors.join("; ")}`);
    }
    throw error;
  }
}

function renderPreflight(plan, runtime, force) {
  const lines = ["", "◆ Jacobian MCP setup plan"];
  for (const entry of plan) {
    lines.push(`  ◇ ${entry.client.displayName} — ${entry.action}`);
    lines.push(`    ${entry.path}`);
  }
  lines.push("", "  Launcher");
  lines.push(`    ${runtime.command} ${runtime.args.join(" ")}`);
  lines.push("    Exact package version is pinned; first client start may use npm and uv caches.");
  lines.push("", "  Skill");
  for (const entry of plan) lines.push(`    ${entry.client.displayName}: ${entry.skill.path} — ${entry.skill.action}`);
  lines.push("", "  Setup writes the selected client configuration entries and Jacobian skill.");
  lines.push("  It does not install or update uv, Python, Node.js, or any agent.");
  if (force) lines.push("  Explicit override: an unmanaged Jacobian skill may be replaced.");
  return lines.join("\n");
}

function report({ plan, runtime, dryRun, cancelled, force }) {
  return {
    status: cancelled ? "cancelled" : dryRun ? "planned" : "configured",
    dry_run: dryRun,
    cancelled,
    force,
    launcher: runtime,
    clients: plan.map((entry) => ({
      client: entry.client.id,
      display_name: entry.client.displayName,
      detected: entry.detected,
      path: entry.path,
      action: entry.action,
      skill_path: entry.skill.path,
      skill_action: entry.skill.action,
    })),
  };
}

function printReport(value, json) {
  if (json) {
    process.stdout.write(`${JSON.stringify(value)}\n`);
    return;
  }
  if (value.cancelled) {
    console.log("Jacobian setup cancelled. No changes were made.");
    return;
  }
  if (value.dry_run) {
    console.log("Jacobian setup dry-run complete. No changes were made.");
    return;
  }
  const names = value.clients.map((client) => client.display_name).join(", ");
  console.log(`◆ Jacobian MCP and skill are configured for ${names}.`);
  console.log("  Restart or reload those clients, then use math.find to discover an operation.");
}

async function promptForClients(detected) {
  const { checkbox } = await import("@inquirer/prompts");
  try {
    return await checkbox(
      {
        message: "Which agents should use Jacobian?",
        choices: CLIENTS.map((client) => ({
          name: `${client.displayName}${detected.has(client.id) ? " — detected" : ""}`,
          value: client.id,
          checked: detected.has(client.id),
        })),
        loop: false,
        required: false,
      },
      { input: process.stdin, output: process.stderr },
    );
  } catch (error) {
    if (error && error.name === "ExitPromptError") return null;
    throw error;
  }
}

async function confirmPlan() {
  const { confirm } = await import("@inquirer/prompts");
  try {
    return await confirm(
      { message: "Apply these changes?", default: false },
      { input: process.stdin, output: process.stderr },
    );
  } catch (error) {
    if (error && error.name === "ExitPromptError") return false;
    throw error;
  }
}

async function runSetup(args, version, command = "setup") {
  const options = parseArgs(args);
  if (options.help) {
    process.stdout.write(setupHelp(command));
    return;
  }
  const explicit = options.all ? CLIENTS.map((client) => client.id) : options.clients;
  const interactive = isInteractive() && !options.json;
  if ((options.json || !interactive) && explicit.length === 0) {
    throw new SetupError("non-interactive setup requires one or more client flags or --all");
  }
  if (!options.dryRun && !interactive && !options.yes) {
    throw new SetupError("non-interactive setup requires --yes or --dry-run; no changes were made");
  }
  if (!options.dryRun && options.yes && explicit.length === 0) {
    throw new SetupError("--yes requires one or more client flags or --all");
  }
  const home = homeDirectory();
  const detected = detectClients(home);
  const clientIds = explicit.length > 0 ? explicit : await promptForClients(detected);
  if (clientIds === null) {
    printReport(report({ plan: [], runtime: launcher(version), dryRun: false, cancelled: true, force: options.force }), options.json);
    return;
  }
  if (clientIds.length === 0) {
    printReport(report({ plan: [], runtime: launcher(version), dryRun: options.dryRun, cancelled: true, force: options.force }), options.json);
    return;
  }
  assertUvAvailable();
  const { plan, runtime, changes } = await buildPlan(clientIds, home, version, options.force);
  if (options.dryRun) {
    if (!options.json) process.stderr.write(`${renderPreflight(plan, runtime, options.force)}\n`);
    printReport(report({ plan, runtime, dryRun: true, cancelled: false, force: options.force }), options.json);
    return;
  }
  if (!options.yes) {
    process.stderr.write(`${renderPreflight(plan, runtime, options.force)}\n\n`);
    if (!(await confirmPlan())) {
      printReport(report({ plan, runtime, dryRun: false, cancelled: true, force: options.force }), options.json);
      return;
    }
  }
  await applyPlan(changes);
  printReport(report({ plan, runtime, dryRun: false, cancelled: false, force: options.force }), options.json);
}

module.exports = {
  CLIENTS,
  MANAGED_SETUP_ARGUMENT,
  SetupError,
  buildPlan,
  launcher,
  parseArgs,
  runSetup,
  setupHelp,
};
