// Speech test UI for the local STT server (Canary 180M Flash). No dependencies.
//
//   node server.mjs                      -> http://localhost:4000
//   STT_URL=http://127.0.0.1:8000 node server.mjs
//
// The page talks to /stt/*. This server forwards /stt/* to the STT server, so the
// browser sees one origin (no CORS setup) and the UI works with any hostname.

import { createServer, request } from "node:http";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import net from "node:net";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const STT_URL = new URL(process.env.STT_URL || "http://127.0.0.1:8000");
const PUBLIC_DIR = join(HERE, "public");

const FILES = {
  "/": ["public/index.html", "text/html; charset=utf-8"],
  "/index.html": ["public/index.html", "text/html; charset=utf-8"],
  "/app.js": ["public/app.js", "text/javascript; charset=utf-8"],
  "/style.css": ["public/style.css", "text/css; charset=utf-8"],
  // The real client from this repo, served as-is: no copy, no build step.
  "/stt-client.js": ["../../clients/npm/index.js", "text/javascript; charset=utf-8"],
  "/sample.wav": ["../../tests/fixtures/jfk.wav", "audio/wav"],
  "/batch-summary.json": ["../batch-test/summary.json", "application/json"],
};

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wav": "audio/wav" };

function sendFile(res, path) {
  createReadStream(path)
    .on("error", () => {
      res.writeHead(404, { "content-type": "text/plain" });
      res.end("not found");
    })
    .pipe(res);
}

async function handleStatic(req, res) {
  const url = decodeURIComponent((req.url || "/").split("?")[0]);
  if (FILES[url]) {
    const [relative, type] = FILES[url];
    res.writeHead(200, { "content-type": type });
    return sendFile(res, join(HERE, relative));
  }
  const path = normalize(join(PUBLIC_DIR, url));
  if (!path.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    return res.end();
  }
  try {
    const info = await stat(path);
    if (!info.isFile()) throw new Error("not a file");
  } catch {
    res.writeHead(404, { "content-type": "text/plain" });
    return res.end("not found");
  }
  res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" });
  sendFile(res, path);
}

function proxy(req, res) {
  const path = (req.url || "/").replace(/^\/stt/, "") || "/";
  const upstream = request(
    {
      hostname: STT_URL.hostname,
      port: STT_URL.port || 80,
      path,
      method: req.method,
      headers: { ...req.headers, host: STT_URL.host },
    },
    (response) => {
      res.writeHead(response.statusCode || 502, response.headers);
      response.pipe(res);
    }
  );
  upstream.on("error", (error) => {
    res.writeHead(502, { "content-type": "application/json" });
    res.end(
      JSON.stringify({
        error: { message: `STT server not reachable at ${STT_URL.href}: ${error.message}` },
      })
    );
  });
  req.pipe(upstream);
}

const server = createServer((req, res) => {
  if ((req.url || "").startsWith("/stt/")) return proxy(req, res);
  return handleStatic(req, res);
});

// Forward the streaming WebSocket (/stt/ws/transcribe) to the STT server.
server.on("upgrade", (req, socket, head) => {
  const url = req.url || "";
  if (!url.startsWith("/stt/ws/")) {
    socket.destroy();
    return;
  }
  const upstream = net.connect(Number(STT_URL.port || 80), STT_URL.hostname, () => {
    let handshake = `GET ${url.replace(/^\/stt/, "")} HTTP/1.1\r\n`;
    for (let i = 0; i < req.rawHeaders.length; i += 2) {
      handshake += `${req.rawHeaders[i]}: ${req.rawHeaders[i + 1]}\r\n`;
    }
    upstream.write(handshake + "\r\n");
    if (head?.length) upstream.write(head);
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`test UI:    http://localhost:${PORT}`);
  console.log(`STT server: ${STT_URL.href}`);
});
