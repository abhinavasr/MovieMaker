// Studio graphics: HyperFrames templates rendered to video on the CPU (2026-12-08).
// POST /render {template, data, width, height, seconds, fps?, alpha?} -> video bytes
// (video/mp4, or video/quicktime ProRes 4444 with alpha when alpha is true).
// The planner only fills `data`; the templates are reviewed HTML (see RULES.md).
import http from "node:http";
import { spawn } from "node:child_process";
import { mkdtemp, mkdir, readFile, writeFile, cp, rm, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const ROOT = path.dirname(new URL(import.meta.url).pathname);
const TEMPLATES = path.join(ROOT, "templates");
const CLI = path.join(ROOT, "node_modules", ".bin", "hyperframes");
const GSAP = path.join(ROOT, "node_modules", "gsap", "dist", "gsap.min.js");
const PORT = Number(process.env.PORT || 8100);
const MAX_JOBS = Number(process.env.GRAPHICS_JOBS || 2);
const names = new Set((await readdir(TEMPLATES, { withFileTypes: true }))
  .filter((d) => d.isDirectory()).map((d) => d.name));

let running = 0;
const waiting = [];
async function slot() {
  if (running < MAX_JOBS) { running++; return; }
  await new Promise((r) => waiting.push(r));
  running++;
}
function free() { running--; const next = waiting.shift(); if (next) next(); }

function run(args, cwd, timeoutMs) {
  return new Promise((resolve, reject) => {
    const p = spawn(CLI, args, { cwd, env: process.env });
    let err = "";
    p.stdout.on("data", () => {});
    p.stderr.on("data", (d) => { err = (err + d).slice(-4000); });
    const t = setTimeout(() => p.kill("SIGKILL"), timeoutMs);
    p.on("close", (code) => { clearTimeout(t); code === 0 ? resolve() : reject(new Error(err || `exit ${code}`)); });
  });
}

const even = (n) => Math.max(64, Math.round(Number(n) / 2) * 2);

async function render(body) {
  const tpl = String(body.template || "");
  if (!names.has(tpl)) throw Object.assign(new Error(`no template "${tpl}" (have ${[...names].join(", ")})`), { status: 400 });
  const w = even(body.width || 864), h = even(body.height || 480);
  const seconds = Math.min(60, Math.max(1, Number(body.seconds) || 5));
  const fps = Math.min(60, Math.max(12, Math.round(Number(body.fps) || 25)));
  const alpha = !!body.alpha;
  const dir = await mkdtemp(path.join(tmpdir(), "hf-"));
  try {
    await cp(path.join(TEMPLATES, tpl), dir, { recursive: true });
    await mkdir(path.join(dir, "assets"), { recursive: true });
    await cp(GSAP, path.join(dir, "assets", "gsap.min.js"));
    const data = JSON.stringify(body.data || {}).replace(/</g, "\\u003c");
    let html = await readFile(path.join(dir, "index.html"), "utf8");
    html = html.replaceAll("{{W}}", String(w)).replaceAll("{{H}}", String(h))
      .replaceAll("{{DUR}}", String(seconds)).replaceAll("{{FPS}}", String(fps))
      .replace("/*DATA*/", `window.__DATA = ${data};`);
    await writeFile(path.join(dir, "index.html"), html);
    const out = path.join(dir, alpha ? "out.mov" : "out.mp4");
    const args = ["render", ".", "-o", out, "-f", String(fps), "--quality", "standard", "--quiet", "--workers", "2"];
    if (alpha) args.push("--format", "mov", "--prores-profile", "4444");
    await run(args, dir, 180000);
    return { bytes: await readFile(out), type: alpha ? "video/quicktime" : "video/mp4" };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

http.createServer(async (req, res) => {
  if (req.method === "GET" && req.url === "/healthz") {
    res.writeHead(200, { "content-type": "application/json" });
    return res.end(JSON.stringify({ ok: true, templates: [...names], running, waiting: waiting.length }));
  }
  if (req.method !== "POST" || req.url !== "/render") { res.writeHead(404); return res.end(); }
  let raw = "";
  for await (const c of req) { raw += c; if (raw.length > 200000) { res.writeHead(413); return res.end(); } }
  let body;
  try { body = JSON.parse(raw); } catch { res.writeHead(400); return res.end("bad json"); }
  await slot();
  const t0 = Date.now();
  try {
    const { bytes, type } = await render(body);
    console.log(`render ${body.template} ${body.width}x${body.height} ${body.seconds}s alpha=${!!body.alpha} ${Date.now() - t0} ms`);
    res.writeHead(200, { "content-type": type, "content-length": bytes.length });
    res.end(bytes);
  } catch (e) {
    console.error(`render ${body.template} failed: ${e.message.slice(-600)}`);
    res.writeHead(e.status || 500, { "content-type": "text/plain" });
    res.end(e.message.slice(-1500));
  } finally { free(); }
}).listen(PORT, () => console.log(`graphics on ${PORT}; templates: ${[...names].join(", ")}`));
