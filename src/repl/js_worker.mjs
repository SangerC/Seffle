import vm from "node:vm";
import readline from "node:readline";
import util from "node:util";
import path from "node:path";
import { createRequire } from "node:module";

// Keep raw stdout exclusively for framed NDJSON protocol; capture process.stdout/stderr writes.
const rawOut = process.stdout.write.bind(process.stdout);
function send(obj) {
  rawOut(JSON.stringify(obj) + "\n");
}

const MAX_CAPTURE_CHARS = 512 * 1024;
let stdoutBuf = [];
let stderrBuf = [];
let stdoutLen = 0;
let stderrLen = 0;
let stdoutCapped = false;
let stderrCapped = false;

function pushStdout(s) {
  if (stdoutCapped) return;
  const str = String(s);
  if (stdoutLen + str.length > MAX_CAPTURE_CHARS) {
    stdoutBuf.push(str.slice(0, Math.max(0, MAX_CAPTURE_CHARS - stdoutLen)) + "\n... [capture capped at 512KB]");
    stdoutLen = MAX_CAPTURE_CHARS;
    stdoutCapped = true;
  } else {
    stdoutBuf.push(str);
    stdoutLen += str.length;
  }
}

function pushStderr(s) {
  if (stderrCapped) return;
  const str = String(s);
  if (stderrLen + str.length > MAX_CAPTURE_CHARS) {
    stderrBuf.push(str.slice(0, Math.max(0, MAX_CAPTURE_CHARS - stderrLen)) + "\n... [capture capped at 512KB]");
    stderrLen = MAX_CAPTURE_CHARS;
    stderrCapped = true;
  } else {
    stderrBuf.push(str);
    stderrLen += str.length;
  }
}

process.stdout.write = (chunk) => { pushStdout(chunk); return true; };
process.stderr.write = (chunk) => { pushStderr(chunk); return true; };
process.on("unhandledRejection", (r) => pushStderr(`[unhandledRejection] ${r?.stack ?? String(r)}\n`));
process.on("uncaughtException", (e) => pushStderr(`[uncaughtException] ${e?.stack ?? String(e)}\n`));

let rpcSeq = 0;
const pendingHost = new Map();

function hostCall(method, params = {}) {
  const id = ++rpcSeq;
  return new Promise((resolve, reject) => {
    pendingHost.set(id, { resolve, reject });
    send({ type: "host_call", id, method, params });
  });
}

function extractOneId(x) {
  if (x == null) return null;
  if (typeof x === "object") {
    const id = x.id ?? x.job_id ?? null;
    return id == null ? null : String(id);
  }
  const s = String(x);
  return s.length > 0 ? s : null;
}

function extractIds(items) {
  if (items == null) return [];
  if (Array.isArray(items)) return items.map(extractOneId).filter(Boolean);
  const v = extractOneId(items);
  return v ? [v] : [];
}

// Thin async wrappers over canonical Rust HostBridge
const read = (filePath, start = null, end = null, numbered = false) =>
  hostCall("fs.read", { path: filePath, start, end, numbered: Boolean(numbered) });
const write = (filePath, content) => hostCall("fs.write", { path: filePath, content });
const edit = (filePath, oldStr, newStr, count = 1) =>
  hostCall("fs.edit", { path: filePath, old: oldStr, new: newStr, count });
const apply_patch = (patchText) => hostCall("fs.apply_patch", { patch: patchText });
const glob = (pattern = "**/*", root = ".", max_files = 2000) =>
  hostCall("fs.glob", { pattern, path: root, max_files });
const grep = (pattern, root = ".", opts = {}) =>
  hostCall("fs.grep", {
    pattern,
    path: root,
    glob_filter: opts.glob_filter ?? null,
    context: opts.context ?? 0,
    max_hits: opts.max_hits ?? 100,
    ignore_case: Boolean(opts.ignore_case),
  });
const run = async (command, opts = {}) => {
  const res = await hostCall("jobs.run", {
    command,
    timeout_ms: Math.round((opts.timeout ?? 15) * 1000),
    cwd: opts.cwd ?? null,
    pty: Boolean(opts.pty),
    kill_on_timeout: Boolean(opts.kill_on_timeout),
  });
  if (res.cancelled) throw new Error("command cancelled");
  const completed = Boolean(res.completed);
  const cr = {
    completed,
    running: !completed,
    ok: completed && res.exit_code === 0,
    code: res.exit_code ?? -1,
    job_id: res.job_id,
    stdout: res.stdout ?? "",
    stderr: res.stderr ?? "",
    duration_ms: res.elapsed_ms ?? 0,
    log_path: res.log_path ?? null,
  };
  if (opts.check && completed && cr.code !== 0) {
    throw new Error(`command failed (code=${cr.code}): ${cr.stderr || cr.stdout}`);
  }
  return cr;
};
const sh = (command, opts = {}) => run(command, { timeout: 30, ...opts });

const wait = (opts = {}) =>
  hostCall("wait.wait", {
    job_ids: extractIds(opts.jobs ?? opts.job_ids),
    agent_ids: extractIds(opts.agents ?? opts.agent_ids),
    mcp_ids: extractIds(opts.mcp ?? opts.mcp_ids),
    until_regex: opts.until ?? opts.until_regex ?? null,
    wait_all: Boolean(opts.wait_all),
    timeout_ms: opts.timeout_ms ?? 30000,
  });

const yield_until = (opts = {}) =>
  hostCall("wait.yield_until", {
    job_ids: extractIds(opts.jobs ?? opts.job_ids),
    agent_ids: extractIds(opts.agents ?? opts.agent_ids),
    mcp_ids: extractIds(opts.mcp ?? opts.mcp_ids),
    until_regex: opts.until ?? opts.until_regex ?? null,
    wait_all: Boolean(opts.wait_all),
    timeout_ms: opts.timeout_ms ?? 300000,
  });

const JS_IDENT_RE = /^[A-Za-z_$][A-Za-z0-9_$]*$/;

const ctxApi = {
  stats: () => hostCall("ctx.stats"),
  checkpoint: (name, include_current = true) => hostCall("ctx.checkpoint", { name, include_current: Boolean(include_current) }),
  rewind: (target, summary, keep_vars = []) => hostCall("ctx.rewind", { target, summary, keep_vars }),
  compact: (summary, keep_vars = []) => hostCall("ctx.compact", { summary, keep_vars }),
  save_vars: (names) => {
    const req = typeof names === "string" ? [names] : Array.isArray(names) ? names.map(String) : [];
    const payload = {};
    const skipped = [];
    for (const k of req) {
      if (!k || BUILTIN_KEYS.has(k) || !JS_IDENT_RE.test(k) || k.startsWith("__")) {
        skipped.push(`${k} (invalid/builtin name)`);
        continue;
      }
      if (!(k in sandbox)) {
        skipped.push(`${k} (not defined)`);
        continue;
      }
      const v = sandbox[k];
      if (v === undefined || typeof v === "function" || typeof v === "symbol") {
        skipped.push(`${k} (not JSON-serializable: ${typeof v})`);
        continue;
      }
      try {
        payload[k] = JSON.parse(JSON.stringify(v));
      } catch (e) {
        skipped.push(`${k} (not JSON-serializable: ${e.message})`);
      }
    }
    return hostCall("ctx.save_vars", { vars: payload, skipped });
  },
  saved_vars: () => hostCall("ctx.saved_vars"),
};

const jobsApi = {
  spawn: (command, cwd = null, pty = false) => hostCall("jobs.spawn", { command, cwd, pty: Boolean(pty) }),
  wait: (job_ids, timeout_ms = 30000, until_regex = null, wait_all = false) =>
    hostCall("jobs.wait", { job_ids: extractIds(job_ids), timeout_ms, until_regex, wait_all }),
  yield_until: (job_ids, until_regex = null, timeout_ms = 300000, wait_all = false) =>
    hostCall("jobs.yield_until", { job_ids: extractIds(job_ids), until_regex, timeout_ms, wait_all }),
  tail: (job_id, lines = 50) => hostCall("jobs.tail", { id: extractIds(job_id)[0], lines }),
  output: (job_id) => hostCall("jobs.output", { id: extractIds(job_id)[0] }),
  list: () => hostCall("jobs.list"),
  kill: (job_id) => hostCall("jobs.kill", { id: extractIds(job_id)[0] }),
};

const agentsApi = {
  spawn: (task, opts = {}) =>
    hostCall("agents.spawn", { task, cwd: opts.cwd ?? null, model: opts.model ?? null, mode: opts.mode ?? null, max_steps: opts.max_steps ?? 24, inherit_prefix: Boolean(opts.inherit_prefix) }),
  wait: (agent_ids, wait_all = true, timeout_ms = 120000) =>
    hostCall("agents.wait", { agent_ids: extractIds(agent_ids), timeout_ms, wait_all: Boolean(wait_all) }),
  yield_until: (agent_ids, wait_all = true, timeout_ms = 300000) =>
    hostCall("agents.yield_until", { agent_ids: extractIds(agent_ids), timeout_ms, wait_all: Boolean(wait_all) }),
  status: (id) => hostCall("agents.status", { id: extractIds(id)[0] }),
  list: () => hostCall("agents.list"),
  cancel: (id) => hostCall("agents.cancel", { id: extractIds(id)[0] }),
};

const mcpApi = new Proxy(
  {
    servers: () => hostCall("mcp.servers"),
    list: (server = null, query = null) => {
      const p = {};
      if (server != null) p.server = server;
      if (query != null) p.query = query;
      return hostCall("mcp.list", p);
    },
    help: (server, tool = null, query = null) => {
      const p = { server, tool };
      if (query != null) p.query = query;
      return hostCall("mcp.help", p);
    },
    call: (server, tool, args = {}) => hostCall("mcp.call", { server, tool, arguments: args }),
    spawn: async (server, tool, args = {}) => {
      const res = await hostCall("mcp.spawn", { server, tool, arguments: args });
      return res && typeof res === "object" && "id" in res ? res.id : String(res);
    },
    result: (task_id) => hostCall("mcp.result", { id: extractIds(task_id)[0] }),
    cancel: (task_id) => hostCall("mcp.cancel", { id: extractIds(task_id)[0] }),
    tasks: () => hostCall("mcp.tasks"),
    resources: (server = null) => hostCall("mcp.resources", server ? { server } : {}),
    read_resource: (server, uri) => hostCall("mcp.read_resource", { server, uri }),
    prompts: (server = null) => hostCall("mcp.prompts", server ? { server } : {}),
    get_prompt: (server, name, args = {}) => hostCall("mcp.get_prompt", { server, name, arguments: args }),
  },
  {
    get(target, prop) {
      if (prop in target) return target[prop];
      return new Proxy({}, {
        get(_, tool) {
          return (args = {}) => hostCall("mcp.call", { server: String(prop), tool: String(tool), arguments: args });
        },
      });
    },
  }
);

let outStore = {};
let sandbox = null;
const BUILTIN_KEYS = new Set([
  "read", "write", "edit", "apply_patch", "glob", "grep", "sh", "run",
  "wait", "yield_until",
  "ctx", "jobs", "agents", "mcp", "out", "_",
  "console", "Buffer", "setTimeout", "clearTimeout", "setInterval", "clearInterval",
  "URL", "URLSearchParams", "TextEncoder", "TextDecoder", "AbortController",
  "structuredClone", "queueMicrotask", "fetch", "process", "require",
]);

function initSandbox() {
  outStore = {};
  const capturedConsole = {
    log: (...a) => pushStdout(a.map((x) => (typeof x === "string" ? x : util.inspect(x, { depth: 3 }))).join(" ") + "\n"),
    error: (...a) => pushStderr(a.map((x) => (typeof x === "string" ? x : util.inspect(x, { depth: 3 }))).join(" ") + "\n"),
    warn: (...a) => pushStderr(a.map((x) => (typeof x === "string" ? x : util.inspect(x, { depth: 3 }))).join(" ") + "\n"),
  };
  const replRequire = createRequire(path.join(process.cwd(), "package.json"));
  sandbox = vm.createContext({
    read, write, edit, apply_patch, glob, grep, sh, run,
    wait, yield_until,
    ctx: ctxApi, jobs: jobsApi, agents: agentsApi, mcp: mcpApi,
    out: outStore, _: undefined, console: capturedConsole,
    Buffer, setTimeout, clearTimeout, setInterval, clearInterval,
    URL, URLSearchParams, TextEncoder, TextDecoder, AbortController,
    structuredClone, queueMicrotask, fetch, process, require: replRequire,
  });
}

function formatManifest(keepVars = []) {
  const vars = [];
  for (const k of Object.keys(sandbox)) {
    if (BUILTIN_KEYS.has(k)) continue;
    const v = sandbox[k];
    vars.push(`${k}: ${Array.isArray(v) ? `Array(${v.length})` : typeof v}`);
  }
  const lines = [];
  if (keepVars?.length) lines.push("- kept vars: " + keepVars.map((k) => `${k}: ${k in sandbox ? typeof sandbox[k] : "<undefined>"}`).join(", "));
  lines.push("- live vars: " + (vars.length ? vars.slice(0, 25).join(", ") : "(none)"));
  const keys = Object.keys(outStore);
  if (keys.length) lines.push(`- saved turn outputs: out[${keys[0]}..${keys[keys.length - 1]}] (${keys.length} cells)`);
  return lines.join("\n");
}

// Lift top-level `var|let|const name =` declarations uniformly for BOTH sync and async cells
// (prevents V8 lexical shadowing between sync and async cells!) while preserving strings,
// template literals, comments, and regex literals verbatim.
function liftTopLevelDecls(code) {
  let out = "";
  let i = 0;
  let brace = 0, paren = 0, bracket = 0;
  const topStatements = [];
  let prevNonWs = "";

  const isIdentStart = (c) => /[A-Za-z_$]/.test(c);
  const isIdent = (c) => /[A-Za-z0-9_$]/.test(c);

  while (i < code.length) {
    const ch = code[i];
    const next = code[i + 1];

    if (ch === "/" && next === "/") {
      const nl = code.indexOf("\n", i);
      const end = nl === -1 ? code.length : nl + 1;
      out += code.slice(i, end);
      i = end;
      continue;
    }
    if (ch === "/" && next === "*") {
      const end = code.indexOf("*/", i + 2);
      const stop = end === -1 ? code.length : end + 2;
      out += code.slice(i, stop);
      i = stop;
      continue;
    }
    // Skip regex literals (when `/` follows an operator/delimiter or start of input)
    if (ch === "/" && next !== "/" && next !== "*" && (!prevNonWs || "=(,[!&|?:;{}\n+-*%^~".includes(prevNonWs))) {
      let j = i + 1;
      let inClass = false;
      while (j < code.length && code[j] !== "\n") {
        if (code[j] === "\\") { j += 2; continue; }
        if (code[j] === "[") inClass = true;
        else if (code[j] === "]") inClass = false;
        else if (code[j] === "/" && !inClass) { j++; break; }
        j++;
      }
      while (j < code.length && /[a-z]/i.test(code[j])) j++;
      out += code.slice(i, j);
      prevNonWs = "/";
      i = j;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const quote = ch;
      let j = i + 1;
      while (j < code.length) {
        if (code[j] === "\\") { j += 2; continue; }
        if (code[j] === quote) { j++; break; }
        j++;
      }
      out += code.slice(i, j);
      prevNonWs = quote;
      i = j;
      continue;
    }

    if (ch === "{") brace++;
    else if (ch === "}") brace = Math.max(0, brace - 1);
    else if (ch === "(") paren++;
    else if (ch === ")") paren = Math.max(0, paren - 1);
    else if (ch === "[") bracket++;
    else if (ch === "]") bracket = Math.max(0, bracket - 1);

    if (brace === 0 && paren === 0 && bracket === 0) {
      if (ch === ";" || ch === "\n") {
        // Don't mark a statement boundary if the next non-whitespace token continues an expression!
        let look = i + 1;
        while (look < code.length && /[ \t\r\n]/.test(code[look])) look++;
        const nxt = code[look] ?? "";
        const isContinuation = nxt && "+-*/.?:&|)]".includes(nxt);
        if (ch === ";" || !isContinuation) {
          topStatements.push(out.length + 1);
        }
      }
      const atStart = i === 0 || code[i - 1] === "\n" || code[i - 1] === ";" || /\s/.test(code[i - 1]);
      if (atStart && code.startsWith("async function ", i)) {
        let k = i + 15;
        while (k < code.length && /\s/.test(code[k])) k++;
        if (k < code.length && isIdentStart(code[k])) {
          let idEnd = k + 1;
          while (idEnd < code.length && isIdent(code[idEnd])) idEnd++;
          const name = code.slice(k, idEnd);
          out += `globalThis.${name} = async function ${name}`;
          prevNonWs = name[name.length - 1];
          i = idEnd;
          continue;
        }
      }
      if (atStart && code.startsWith("function ", i)) {
        let k = i + 9;
        while (k < code.length && /\s/.test(code[k])) k++;
        if (k < code.length && isIdentStart(code[k])) {
          let idEnd = k + 1;
          while (idEnd < code.length && isIdent(code[idEnd])) idEnd++;
          const name = code.slice(k, idEnd);
          out += `globalThis.${name} = function ${name}`;
          prevNonWs = name[name.length - 1];
          i = idEnd;
          continue;
        }
      }
      if (atStart && code.startsWith("class ", i)) {
        let k = i + 6;
        while (k < code.length && /\s/.test(code[k])) k++;
        if (k < code.length && isIdentStart(code[k])) {
          let idEnd = k + 1;
          while (idEnd < code.length && isIdent(code[idEnd])) idEnd++;
          const name = code.slice(k, idEnd);
          out += `globalThis.${name} = class ${name}`;
          prevNonWs = name[name.length - 1];
          i = idEnd;
          continue;
        }
      }
      if (atStart && (code.startsWith("var ", i) || code.startsWith("let ", i) || code.startsWith("const ", i))) {
        const kwEnd = code.indexOf(" ", i);
        let k = kwEnd + 1;
        while (k < code.length && /\s/.test(code[k])) k++;
        if (k < code.length && isIdentStart(code[k])) {
          let idEnd = k + 1;
          while (idEnd < code.length && isIdent(code[idEnd])) idEnd++;
          let eq = idEnd;
          while (eq < code.length && /\s/.test(code[eq])) eq++;
          if (code[eq] === "=" && code[eq + 1] !== "=") {
            const name = code.slice(k, idEnd);
            out += `globalThis.${name} =`;
            prevNonWs = "=";
            i = eq + 1;
            continue;
          }
        }
      }
    }

    if (!/\s/.test(ch)) prevNonWs = ch;
    out += ch;
    i++;
  }
  return { out, topStatements };
}

function prepareAsyncCell(code) {
  const { out, topStatements } = liftTopLevelDecls(code);
  let lastStart = 0;
  for (let idx = topStatements.length - 1; idx >= 0; idx--) {
    const pos = topStatements[idx];
    if (out.slice(pos).trim().length > 0) {
      lastStart = pos;
      break;
    }
  }
  const tail = out.slice(lastStart).trim();
  const isStmt = /^(?:return|throw|if|for|while|do|switch|try|function|class|break|continue|debugger|globalThis\.)\b/.test(tail);
  if (tail && !isStmt) {
    const prefix = out.slice(0, lastStart);
    // Use newline before `);` so trailing `// comment` in `tail` doesn't comment out `);`!
    const candidate = `(async () => {\n${prefix}\nreturn (\n${tail.replace(/;+\s*$/, "")}\n);\n})()`;
    try {
      new vm.Script(candidate);
      return candidate;
    } catch {
      // Fall back to plain async IIFE if tail isn't a standalone expression.
    }
  }
  return `(async () => {\n${out}\n})()`;
}

async function evalCell(cellIndex, code) {
  stdoutBuf = [];
  stderrBuf = [];
  stdoutLen = 0;
  stderrLen = 0;
  stdoutCapped = false;
  stderrCapped = false;
  let value = null;
  let error = null;
  const t0 = Date.now();
  try {
    let res;
    if (!/\bawait\b/.test(code)) {
      const { out } = liftTopLevelDecls(code);
      res = vm.runInContext(out, sandbox, { filename: "<repl>" });
      if (res && typeof res.then === "function") {
        res = await res;
      }
    } else {
      const wrapped = prepareAsyncCell(code);
      res = await vm.runInContext(wrapped, sandbox, { filename: "<repl>" });
    }
    if (res !== undefined) {
      sandbox._ = res;
      value = typeof res === "string" ? res : util.inspect(res, { depth: 3 });
    }
  } catch (e) {
    error = e?.stack ?? String(e);
  }
  const entry = {
    cell_index: cellIndex, stdout: stdoutBuf.join(""), stderr: stderrBuf.join(""),
    value, error, duration_ms: Date.now() - t0, timed_out: false, state_lost: false,
  };
  outStore[cellIndex] = entry;
  return entry;
}

initSandbox();
send({ type: "ready", mode: "js", cwd: process.cwd() });

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  const msg = JSON.parse(trimmed);
  if (msg.type === "host_response") {
    const p = pendingHost.get(msg.id);
    if (p) {
      pendingHost.delete(msg.id);
      if (msg.error) p.reject(new Error(msg.error));
      else p.resolve(msg.result);
    }
    return;
  }
  if (msg.type === "eval") send({ type: "eval_result", result: await evalCell(msg.cell_index, msg.code) });
  else if (msg.type === "memory_manifest") send({ type: "memory_manifest_result", manifest: formatManifest(msg.keep_vars) });
  else if (msg.type === "restore_vars") {
    const rawVars = msg.vars && typeof msg.vars === "object" ? msg.vars : {};
    const restored = [];
    const skipped = [];
    for (const [k, v] of Object.entries(rawVars)) {
      if (!k || BUILTIN_KEYS.has(k) || !JS_IDENT_RE.test(k) || k.startsWith("__")) {
        skipped.push(`${k} (invalid/builtin name)`);
        continue;
      }
      sandbox[k] = v;
      restored.push(k);
    }
    restored.sort();
    skipped.sort();
    send({ type: "restore_vars_result", restored, skipped });
  }
  else if (msg.type === "reset") { initSandbox(); send({ type: "reset_ok" }); }
  else if (msg.type === "shutdown") process.exit(0);
});
