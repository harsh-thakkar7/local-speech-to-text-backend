// Speech test page. Uses the repo npm client served at /stt-client.js.
import { SttClient, streamTranscribe } from "/stt-client.js";

const $ = (id) => document.getElementById(id);
const base = new URL("/stt", location.href).toString().replace(/\/$/, "");

const state = { media: null, recorder: null, stream: null, chunks: [], startedAt: 0, transcript: "", duration: 0 };

$("baseUrl").textContent = `Server: ${base} · Model: Canary 180M Flash (nvidia/canary-180m-flash)`;

function setStatus(text, kind = "") {
  $("serverText").textContent = text;
  $("dot").className = "dot" + (kind ? " " + kind : "");
}
function showError(m) { $("error").textContent = m || ""; }
function model() { return $("model").value || undefined; }
function language() { return $("language").value || "en"; }
function stamp(s) {
  const v = Math.max(0, Number(s) || 0);
  const m = Math.floor(v / 60);
  return `${String(m).padStart(2, "0")}:${(v - m * 60).toFixed(1).padStart(4, "0")}`;
}
function setMetric(n, v) { $("m-" + n).textContent = v; }

function clearOutput() {
  state.transcript = ""; state.duration = 0;
  $("segments").innerHTML = '<p class="empty">Listening…</p>';
  $("partial").textContent = ""; showError("");
  setMetric("audio", "—"); setMetric("speed", "—"); setMetric("language", "—"); setMetric("time", "—");
  updateWer();
}

function addSegment(seg, pending = false) {
  const empty = $("segments").querySelector(".empty");
  if (empty) empty.remove();
  const node = document.createElement("div");
  node.className = "segment" + (pending ? " pending" : "");
  if (pending) node.id = "pending-seg";
  node.innerHTML = '<span class="time"></span><span class="text"></span>';
  node.querySelector(".time").textContent = `${stamp(seg.start)} → ${stamp(seg.end)}`;
  node.querySelector(".text").textContent = seg.text;
  $("segments").appendChild(node);
}

function addFinal(ev) {
  document.getElementById("pending-seg")?.remove();
  $("partial").textContent = "";
  const segs = ev.segments?.length ? ev.segments : [ev];
  for (const s of segs) addSegment(s);
  state.transcript = [state.transcript, ev.text].filter(Boolean).join(" ");
  state.duration = Math.max(state.duration, ev.end || 0);
  setMetric("audio", `${state.duration.toFixed(1)} s`);
  if (ev.language) setMetric("language", ev.language);
  const el = (performance.now() - state.startedAt) / 1000;
  if (el > 0 && state.duration > 0) setMetric("speed", `${(state.duration / el).toFixed(1)}x realtime`);
  updateWer();
}

function renderResult(result) {
  $("segments").innerHTML = "";
  if (!result.segments?.length) $("segments").innerHTML = '<p class="empty">No speech found in this audio.</p>';
  for (const s of result.segments || []) addSegment(s);
  state.transcript = result.text || "";
  state.duration = result.duration || 0;
  setMetric("audio", `${state.duration.toFixed(1)} s`);
  setMetric("language", result.language || "—");
  updateWer();
}

async function checkHealth() {
  try {
    const r = await fetch(`${base}/health`);
    const info = await r.json();
    if (!r.ok) throw new Error(info.error?.message || r.statusText);
    setStatus(`${info.backend} · ${info.model}`, "ok");
    $("chipModel").textContent = `model: ${info.backend}/${info.model}`;
    if (info.model) $("chipModel").title = info.model;
  } catch (e) {
    setStatus("server not reachable", "bad");
    showError(`Cannot reach ${base}. Start the STT server first. (${e.message})`);
  }
}

async function transcribeBlob(blob, filename) {
  showError("");
  const started = performance.now();
  $("record").disabled = true;
  try {
    const client = new SttClient({ baseUrl: base, model: model() || "whisper-1" });
    const result = await client.transcribe(blob, {
      filename, responseFormat: "verbose_json",
      timestampGranularities: ["segment"], language: language(),
    });
    const secs = (performance.now() - started) / 1000;
    renderResult(result);
    setMetric("time", `${secs.toFixed(2)} s`);
    if (result.duration > 0) setMetric("speed", `${(result.duration / secs).toFixed(1)}x realtime`);
  } catch (e) { showError(e.message); }
  finally { $("record").disabled = false; }
}

async function startRecording() {
  clearOutput();
  const mime = ["audio/webm;codecs=opus", "audio/webm"].find((t) => window.MediaRecorder?.isTypeSupported?.(t));
  try {
    state.media = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (e) { showError(`Microphone failed: ${e.message}`); return; }
  state.startedAt = performance.now(); state.chunks = [];
  $("record").disabled = true; $("stop").disabled = false;
  $("segments").innerHTML = '<p class="empty">Listening… speak now.</p>';
  if (mime) {
    state.stream = streamTranscribe({
      baseUrl: base, language: language(), model: model(),
      onPartial: (ev) => { $("partial").textContent = ev.text; },
      onFinal: addFinal,
      onError: (e) => showError(e.message),
      onDone: () => finish(),
      onReady: (ev) => { $("chipModel").textContent = `model: ${ev.backend}/${ev.model}`; setMetric("language", ev.language || "—"); },
    });
    state.recorder = new MediaRecorder(state.media, { mimeType: mime });
    state.recorder.ondataavailable = (e) => { if (e.data?.size) state.stream?.send(e.data); };
    state.recorder.start(250);
    setStatus("recording (live)", "live");
  } else {
    state.recorder = new MediaRecorder(state.media);
    state.recorder.ondataavailable = (e) => { if (e.data?.size) state.chunks.push(e.data); };
    state.recorder.onstop = () => transcribeBlob(new Blob(state.chunks, { type: state.recorder?.mimeType || "audio/mp4" }), "recording.mp4");
    state.recorder.start();
    setStatus("recording (sent on stop)", "live");
  }
}

function finish() {
  $("record").disabled = false; $("stop").disabled = true;
  setMetric("time", `${((performance.now() - state.startedAt) / 1000).toFixed(2)} s`);
  checkHealth();
}
function stopRecording() {
  if (state.recorder?.state !== "inactive") state.recorder?.stop();
  state.stream?.stop(); state.stream = null;
  state.media?.getTracks().forEach((t) => t.stop()); state.media = null;
  $("stop").disabled = true; checkHealth();
}

// Word error rate
function words(text) {
  return text.toLowerCase().normalize("NFKD").replace(/[^\p{L}\p{N}\s']/gu, " ").split(/\s+/).filter(Boolean);
}
function wer(ref, hyp) {
  const r = words(ref), h = words(hyp);
  if (!r.length) return null;
  const d = Array.from({ length: r.length + 1 }, (_, i) => Array.from({ length: h.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= r.length; i++) for (let j = 1; j <= h.length; j++)
    d[i][j] = Math.min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] === h[j-1] ? 0 : 1));
  return { errors: d[r.length][h.length], reference: r.length, hypothesis: h.length };
}
function updateWer() {
  const ref = $("reference").value;
  const box = $("wer"), bar = $("werBar");
  if (!ref.trim()) { box.textContent = "Add a reference text and a transcript."; box.className = "wer"; bar.style.width = "0"; return; }
  if (!state.transcript.trim()) { box.textContent = "No transcript yet."; box.className = "wer"; bar.style.width = "0"; return; }
  const r = wer(ref, state.transcript);
  const pct = (r.errors / r.reference) * 100;
  box.className = "wer " + (pct <= 10 ? "good" : pct <= 25 ? "ok" : "bad");
  box.textContent = `Word error rate ${pct.toFixed(1)}% · ${Math.max(0, r.reference - r.errors)}/${r.reference} words correct · ${r.errors} edits`;
  bar.style.width = `${Math.max(0, 100 - pct)}%`;
  bar.style.background = pct <= 10 ? "var(--good)" : pct <= 25 ? "var(--warn)" : "var(--bad)";
}

$("record").addEventListener("click", startRecording);
$("stop").addEventListener("click", stopRecording);
$("file").addEventListener("change", (e) => { const f = e.target.files?.[0]; if (f) { clearOutput(); transcribeBlob(f, f.name); } e.target.value = ""; });
$("sample").addEventListener("click", async () => {
  clearOutput();
  try {
    const r = await fetch("/sample.wav");
    if (!r.ok) throw new Error("sample clip missing");
    const ref = $("reference");
    if (!ref.value.trim()) ref.value = "Ask not what your country can do for you. Ask what you can do for your country.";
    state.startedAt = performance.now();
    transcribeBlob(await r.blob(), "sample.wav");
    updateWer();
  } catch (e) { showError(e.message); }
});
$("reference").addEventListener("input", updateWer);
$("copy").addEventListener("click", async () => {
  if (!state.transcript) return;
  await navigator.clipboard.writeText(state.transcript);
  $("copy").textContent = "Copied"; setTimeout(() => ($("copy").textContent = "Copy"), 1200);
});
$("clear").addEventListener("click", () => { clearOutput(); $("segments").innerHTML = '<p class="empty">Nothing yet. Press Record, upload a file, or use the sample.</p>'; });

// Show the last batch summary if the server can serve it through /stt/../batch-test? (same-origin file not proxied; best effort)
checkHealth();
