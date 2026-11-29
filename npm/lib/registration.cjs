"use strict";

const { isDeepStrictEqual } = require("node:util");

const TOML = require("@iarna/toml");
const { applyEdits, getNodeValue, modify, parseTree, printParseErrorCode, visit } = require("jsonc-parser");

const { SetupError } = require("./setup-error.cjs");

const SERVER_NAME = "jacobian";
const TOML_MARKER = "# Managed by Jacobian setup.";

function jsonEntry(client, runtime) {
  if (client.kind === "opencode") {
    return {
      type: "local",
      command: [runtime.command, ...runtime.args],
      cwd: ".",
      enabled: true,
    };
  }
  return { command: runtime.command, args: runtime.args };
}

function parseJson(source, filePath) {
  const errors = [];
  const tree = parseTree(source, errors, { allowTrailingComma: true, disallowComments: false });
  if (errors.length > 0) {
    throw new SetupError(
      `invalid JSON configuration at ${filePath}: ${printParseErrorCode(errors[0].error)}`,
    );
  }
  const value = tree && getNodeValue(tree);
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new SetupError(`top-level JSON configuration must be an object: ${filePath}`);
  }
  const objectKeys = [];
  visit(source, {
    onObjectBegin: () => objectKeys.push(new Set()),
    onObjectProperty: (name) => {
      const keys = objectKeys[objectKeys.length - 1];
      if (keys.has(name)) {
        throw new SetupError(`duplicate JSON object key in configuration at ${filePath}`);
      }
      keys.add(name);
    },
    onObjectEnd: () => objectKeys.pop(),
  }, { allowTrailingComma: true, disallowComments: false });
  return value;
}

function planJsonEdit(client, filePath, original, runtime) {
  const source = original === null ? "{}\n" : original;
  const root = parseJson(source, filePath);
  const section = root[client.section];
  if (section !== undefined && (!section || typeof section !== "object" || Array.isArray(section))) {
    throw new SetupError(`${client.section} must be an object: ${filePath}`);
  }
  const current = section && section[SERVER_NAME];
  // jsonc-parser constructs JSON objects with a null prototype.
  const expected = Object.assign(Object.create(null), jsonEntry(client, runtime));
  if (isDeepStrictEqual(current, expected)) return { action: "already current", updated: null };
  const edits = modify(source, [client.section, SERVER_NAME], expected, {
    formattingOptions: { insertSpaces: true, tabSize: 2, eol: "\n" },
  });
  const updated = applyEdits(source, edits);
  parseJson(updated, filePath);
  return { action: current === undefined ? "create" : "update", updated };
}

function tomlBlock(runtime) {
  const args = runtime.args.map((argument) => JSON.stringify(argument)).join(", ");
  return `${TOML_MARKER}\n[mcp_servers.${SERVER_NAME}]\ncommand = ${JSON.stringify(runtime.command)}\nargs = [${args}]\nstartup_timeout_sec = 120\n`;
}

function tomlTableHeader(keys) {
  const components = keys.map((key) => `(?:${key}|"${key}"|'${key}')`);
  return `\\[[ \\t]*${components.join("[ \\t]*\\.[ \\t]*")}[ \\t]*\\][ \\t]*(?:#[^\\r\\n]*)?(?:\\r?\\n|$)`;
}

function tomlTableSpan(source) {
  const escapedMarker = TOML_MARKER.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const managed = new RegExp(
    `(^|\\r?\\n)${escapedMarker}\\r?\\n${tomlTableHeader(["mcp_servers", SERVER_NAME])}`,
  );
  const table = new RegExp(`(^|\\r?\\n)[ \\t]*${tomlTableHeader(["mcp_servers", SERVER_NAME])}`);
  const header = source.match(managed) || source.match(table);
  if (!header) return null;
  const bodyStart = header.index + header[0].length;
  const nextHeader = /^[ \t]*\[/gm;
  nextHeader.lastIndex = bodyStart;
  const next = nextHeader.exec(source);
  let end = next ? next.index : source.length;
  // Scan the bounded body once, then leave its trailing blank/comment lines
  // with the next table (or EOF). This also handles a comment at bodyStart.
  const lines = source.slice(bodyStart, end).split(/(?<=\n)/);
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    if (!/^[ \t]*(?:#[^\r\n]*)?(?:\r?\n)?$/.test(lines[index])) break;
    end -= lines[index].length;
  }
  return { start: header.index, end, prefix: header[1] };
}

function directTomlEntry(source) {
  const section = new RegExp(`(^|\\r?\\n)[ \\t]*${tomlTableHeader(["mcp_servers"])}`, "g").exec(source);
  if (!section) return null;
  const bodyStart = section.index + section[0].length;
  const nextSection = /(^|\r?\n)[ \t]*\[[^\r\n]+\][ \t]*(?:#[^\r\n]*)?(?:\r?\n|$)/g;
  nextSection.lastIndex = bodyStart;
  const next = nextSection.exec(source);
  const bodyEnd = next ? next.index + next[1].length : source.length;
  const body = source.slice(bodyStart, bodyEnd);
  const assignment = /^[ \t]*(?:jacobian|"jacobian"|'jacobian')[ \t]*=.*(?:\r?\n|$)/m.exec(body);
  if (!assignment) return null;
  return {
    start: bodyStart + assignment.index,
    end: bodyStart + assignment.index + assignment[0].length,
    bodyEnd,
  };
}

function validateTomlEdit(filePath, root, updated, runtime) {
  let parsed;
  try {
    parsed = TOML.parse(updated);
  } catch {
    throw new SetupError(`Jacobian entry cannot be safely updated in ${filePath}`);
  }
  const expected = {
    ...root,
    mcp_servers: {
      ...root.mcp_servers,
      [SERVER_NAME]: {
        command: runtime.command,
        args: runtime.args,
        startup_timeout_sec: 120,
      },
    },
  };
  if (!isDeepStrictEqual(parsed, expected)) {
    throw new SetupError(`Jacobian entry cannot be safely updated in ${filePath}`);
  }
}

function planTomlEdit(filePath, original, runtime) {
  const source = original || "";
  let root;
  try {
    root = source.trim() ? TOML.parse(source) : {};
  } catch (error) {
    throw new SetupError(`invalid TOML configuration at ${filePath}: ${error.message}`);
  }
  const current = root.mcp_servers && root.mcp_servers[SERVER_NAME];
  const block = tomlBlock(runtime);
  if (current !== undefined) {
    const directEntry = directTomlEntry(source);
    if (directEntry) {
      const withoutEntry = `${source.slice(0, directEntry.start)}${source.slice(directEntry.end)}`;
      const insertion = directEntry.bodyEnd - (directEntry.end - directEntry.start);
      const updated = `${withoutEntry.slice(0, insertion)}${block}${withoutEntry.slice(insertion)}`;
      validateTomlEdit(filePath, root, updated, runtime);
      return { action: "update", updated };
    }
    const replacement = tomlTableSpan(source);
    if (!replacement) {
      throw new SetupError(`Jacobian entry cannot be safely updated in ${filePath}`);
    }
    const replacementBlock = replacement.end === source.length
      ? block.trimEnd() + (source.match(/\r?\n$/)?.[0] || "")
      : block;
    const updated = `${source.slice(0, replacement.start)}${replacement.prefix}${replacementBlock}${source.slice(replacement.end)}`;
    validateTomlEdit(filePath, root, updated, runtime);
    if (updated === source) return { action: "already current", updated: null };
    return { action: "update", updated };
  }
  if (root.mcp_servers !== undefined && /^\s*mcp_servers\s*=/m.test(source)) {
    throw new SetupError(`mcp_servers must be a table, not an inline value: ${filePath}`);
  }
  const separator = source.length === 0 || source.endsWith("\n") ? "\n" : "\n\n";
  const updated = `${source}${separator}${block}`;
  validateTomlEdit(filePath, root, updated, runtime);
  return { action: "create", updated };
}

function planRegistration(client, filePath, original, runtime) {
  return client.kind === "toml"
    ? planTomlEdit(filePath, original, runtime)
    : planJsonEdit(client, filePath, original, runtime);
}

module.exports = { planRegistration };
