/**
 * Serve the checked-in TEJAS dashboard for a presentation.
 *
 * This intentionally has no npm dependencies and does not run the data/ML
 * pipeline. It serves the already exported `app/web/data/data.js` payload, so
 * it is the reliable demo path when the source archive or Python environment is
 * unavailable on the presentation laptop.
 *
 * Usage:
 *   node tools/serve_demo.mjs
 *   node tools/serve_demo.mjs --port 8531
 */

import { execFile } from "node:child_process";
import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, normalize, resolve, sep } from "node:path";

const args = process.argv.slice(2);
const portFlag = args.indexOf("--port");
const requestedPort = portFlag === -1 ? 8531 : Number(args[portFlag + 1]);
const port = Number.isInteger(requestedPort) && requestedPort > 0 && requestedPort < 65536
  ? requestedPort
  : 8531;
const webRoot = resolve("app", "web");
const payloadPath = resolve(webRoot, "data", "data.js");

const mimeTypes = {
  ".css": "text/css; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".html": "text/html; charset=utf-8",
  ".jpg": "image/jpeg",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".webp": "image/webp",
};

if (!existsSync(payloadPath) || statSync(payloadPath).size === 0) {
  console.error("Dashboard payload is missing: app/web/data/data.js");
  console.error("Run `python main.py web` on a fully configured data machine to export it.");
  process.exit(1);
}

function requestPath(url) {
  const pathname = decodeURIComponent(new URL(url, "http://localhost").pathname);
  const relative = pathname === "/" ? "index.html" : pathname.replace(/^[/\\]+/, "");
  const candidate = resolve(webRoot, normalize(relative));
  return candidate.startsWith(`${webRoot}${sep}`) || candidate === webRoot ? candidate : null;
}

function presentationIndex() {
  // The source index.html loads checked-in vendor/three.min.js and
  // vendor/echarts.min.js directly, and dashboard.js gracefully falls back
  // to native datetime-local inputs when Flatpickr is unavailable offline.
  return readFileSync(resolve(webRoot, "index.html"), "utf8");
}

const pyCandidates = [
  resolve(".venv", "Scripts", "python.exe"),
  resolve(".venv", "bin", "python"),
  resolve(".venv", "bin", "python3"),
];
const pyExe = pyCandidates.find((p) => existsSync(p))
  ?? (process.platform === "win32" ? "python" : "python3");

let liveCache = { ts: 0, body: null };
const LIVE_TTL_MS = 60_000;

function fetchLiveJson(cb) {
  const now = Date.now();
  if (liveCache.body && now - liveCache.ts < LIVE_TTL_MS) {
    cb(null, liveCache.body);
    return;
  }
  execFile(pyExe, ["-m", "tejas.live"], { cwd: resolve("."), timeout: 25_000, maxBuffer: 4 * 1024 * 1024 }, (err, stdout, stderr) => {
    if (err) {
      if (liveCache.body) { cb(null, liveCache.body); return; }
      cb(new Error(stderr || err.message));
      return;
    }
    liveCache = { ts: Date.now(), body: stdout };
    cb(null, stdout);
  });
}

const server = createServer((request, response) => {
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" });
    response.end("Method not allowed");
    return;
  }

  const pathname = decodeURIComponent(new URL(request.url ?? "/", "http://localhost").pathname);
  if (pathname === "/api/live") {
    fetchLiveJson((err, body) => {
      if (err) {
        response.writeHead(502, { "Content-Type": "application/json; charset=utf-8" });
        response.end(JSON.stringify({ error: String(err.message || err) }));
        return;
      }
      response.writeHead(200, {
        "Cache-Control": "no-store",
        "Content-Type": "application/json; charset=utf-8",
      });
      response.end(request.method === "HEAD" ? undefined : body);
    });
    return;
  }

  const filePath = requestPath(request.url ?? "/");
  if (!filePath || !existsSync(filePath) || !statSync(filePath).isFile()) {
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Not found");
    return;
  }

  if (filePath === resolve(webRoot, "index.html")) {
    const body = presentationIndex();
    response.writeHead(200, {
      "Cache-Control": "no-store",
      "Content-Type": "text/html; charset=utf-8",
    });
    response.end(request.method === "HEAD" ? undefined : body);
    return;
  }

  response.writeHead(200, {
    "Cache-Control": "no-store",
    "Content-Type": mimeTypes[extname(filePath).toLowerCase()] ?? "application/octet-stream",
  });
  if (request.method === "HEAD") {
    response.end();
  } else {
    createReadStream(filePath).pipe(response);
  }
});

server.listen(port, "127.0.0.1", () => {
  console.log("\nTEJAS presentation demo is running.");
  console.log(`Open: http://127.0.0.1:${port}/`);
  console.log("Press Ctrl+C when the demo is finished.\n");
});

server.on("error", (error) => {
  if (error.code === "EADDRINUSE") {
    console.error(`Port ${port} is already in use. Try: node tools/serve_demo.mjs --port 8532`);
  } else {
    console.error(error.message);
  }
  process.exit(1);
});
