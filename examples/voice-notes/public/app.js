// The page uses the published client from this repo, served at /stt-client.js.
import { SttClient, streamTranscribe } from "/stt-client.js";

const $ = (id) => document.getElementById(id);
const base = new URL("/stt", location.href).toString().replace(/\/$/, "");
const client = new SttClient({ baseUrl: base });

const state = {
  recorder: null,
  media: null,
  stream: null,
  chunks: [],
  startedAt: 0,
  transcript: "",
  segments: [],
  duration: 0,
  busy: false,
};

$("baseUrl").textContent = `Server: ${base}`;

function setStatus(text, kind = "") {
  $("serverText").textContent = text;
  $("dot").className = "dot" + (kind ? " " + kind : "");
}

function showError(message) {
  $("error").textContent = message || "";
}

function language() {
  return $("language").value || undefined;
}

function model() {
  return $("model").value || undefined;
}

function stamp(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(value / 60);
  return `${String(minutes).padStart(2, "0")}:${(value - minutes * 60).toFixed(1).padStart(4, "0")}`;
}

function clearOutput() {
  state.transcript = "";
  state.segments = [];
  state.duration = 0;
  $("segments").innerHTML = '<p class="empty">Listening…</p>';
  $("partial").textContent = "";
  showError("");
  setMetric("audio", "—");
  setMetric("speed", "—");
  setMetric("language", "—");
  updateWer();
}

function setMetric(name, value) {
  $("m-" + name).textContent = value;
}

function addSegment(segment, { partial = false } = {}) {
  const empty = $("segments").querySelector(".empty");
  if (empty) empty.remove();
  const node = document.createElement("div");
  node.className = "segment" + (partial ? " pending" : "");
  node.innerHTML = '<span class="time"></span><span class="text"></span>';
  node.querySelector(".time").textContent = `${stamp(segment.start)} → ${stamp(segment.end)}`;
  node.querySelector(".text").textContent = segment.text;
  if (partial) node.id = "partial-segment";
  $("segments").appendChild(node);
  return node;
}

function addFinal(event) {
  const pending = $("partial-segment");
  if (pending) pending.remove();
  $("partial").textContent = "";
  const segments = event.segments?.length ? event.segments : [event];
  for (const segment of segments) addSegment(segment);
  state.transcript = [state.transcript, event.text].filter(Boolean).join(" ");
  state.segments.push(...segments);
  state.duration = Math.max(state.duration, event.end || 0);
  setMetric("audio", `${state.duration.toFixed(1)} s`);
  if (event.language) setMetric("language", event.language);
  const elapsed = (performance.now() - state.startedAt) / 1000;
  if (elapsed > 0 && state.duration > 0) {
    setMetric("speed", `${(state.duration / elapsed).toFixed(1)}x realtime`);
  }
  updateWer();
}

function showPartial(event) {
  $("partial").textContent = event.text;
}

function renderResult(result) {
  $("segments").innerHTML = "";
  if (!result.segments?.length) {
    $("segments").innerHTML = '<p class="empty">No speech was found in this audio.</p>';
  }
  for (const segment of result.segments || []) addSegment(segment);
  state.transcript = result.text || "";
  state.segments = result.segments || [];
  state.duration = result.duration || 0;
  setMetric("audio", `${state.duration.toFixed(1)} s`);
  setMetric("language", result.language || "—");
  updateWer();
}

function setBusy(busy) {
  state.busy = busy;
  $("record").disabled = busy;
  $("file").parentElement.classList.toggle("disabled", busy);
}

async function checkHealth() {
  try {
    const response = await fetch(`${base}/health`);
    const info = await response.json();
    if (!response.ok) throw new Error(info.error?.message || response.statusText);
    setStatus(`${info.backend} · ${info.model} · ${info.device}`, "ok");
  } catch (error) {
    setStatus("STT server not reachable", "bad");
    showError(`Cannot reach ${base}. Start the STT server, then reload. (${error.message})`);
  }
}

async function transcribeBlob(blob, filename) {
  setBusy(true);
  showError("");
  const started = performance.now();
  try {
    const scoped = new SttClient({ baseUrl: base, model: model() || "whisper-1" });
    const result = await scoped.transcribe(blob, {
      filename,
      responseFormat: "verbose_json",
      timestampGranularities: ["segment"],
      language: language(),
    });
    const seconds = (performance.now() - started) / 1000;
    renderResult(result);
    setMetric("time", `${seconds.toFixed(2)} s`);
    if (result.duration > 0) setMetric("speed", `${(result.duration / seconds).toFixed(1)}x realtime`);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

async function startRecording() {
  clearOutput();
  showError("");
  const mime = ["audio/webm;codecs=opus", "audio/webm"].find(
    (type) => window.MediaRecorder?.isTypeSupported?.(type)
  );
  try {
    state.media = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (error) {
    showError(`Microphone access failed: ${error.message}`);
    return;
  }

  state.startedAt = performance.now();
  state.chunks = [];
  $("record").disabled = true;
  $("stop").disabled = false;
  $("segments").innerHTML = '<p class="empty">Listening…</p>';

  if (mime) {
    state.stream = streamTranscribe({
      baseUrl: base,
      language: language(),
      model: model(),
      onPartial: showPartial,
      onFinal: addFinal,
      onError: (error) => showError(error.message),
      onDone: () => finishRecording(),
    });
    state.recorder = new MediaRecorder(state.media, { mimeType: mime });
    state.recorder.ondataavailable = (event) => {
      if (event.data?.size) state.stream?.send(event.data);
    };
    state.recorder.start(250);
    setStatus("recording (live)", "live");
  } else {
    state.recorder = new MediaRecorder(state.media);
    state.recorder.ondataavailable = (event) => {
      if (event.data?.size) state.chunks.push(event.data);
    };
    state.recorder.onstop = () => {
      const blob = new Blob(state.chunks, { type: state.recorder?.mimeType || "audio/mp4" });
      transcribeBlob(blob, "recording.mp4");
    };
    state.recorder.start();
    setStatus("recording (sent on stop)", "live");
  }
}

function stopRecording() {
  if (state.recorder && state.recorder.state !== "inactive") state.recorder.stop();
  if (state.stream) {
    state.stream.stop();
    state.stream = null;
  }
  if (state.media) state.media.getTracks().forEach((track) => track.stop());
  state.media = null;
  $("stop").disabled = true;
  checkHealth();
}

function finishRecording() {
  $("record").disabled = false;
  $("stop").disabled = true;
  setMetric("time", `${((performance.now() - state.startedAt) / 1000).toFixed(2)} s`);
  checkHealth();
}

// Word error rate: edits needed to turn the reference into the transcript.
function words(text) {
  return text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^\p{L}\p{N}\s']/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function wordErrorRate(reference, hypothesis) {
  const ref = words(reference);
  const hyp = words(hypothesis);
  if (!ref.length) return null;
  const table = Array.from({ length: ref.length + 1 }, (_, i) =>
    Array.from({ length: hyp.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0))
  );
  for (let i = 1; i <= ref.length; i += 1) {
    for (let j = 1; j <= hyp.length; j += 1) {
      table[i][j] = Math.min(
        table[i - 1][j] + 1,
        table[i][j - 1] + 1,
        table[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)
      );
    }
  }
  return { errors: table[ref.length][hyp.length], reference: ref.length, hypothesis: hyp.length };
}

function updateWer() {
  const reference = $("reference").value;
  const result = wordErrorRate(reference, state.transcript);
  if (!reference.trim()) {
    $("wer").textContent = "Add a reference text and a transcript to see the word error rate.";
    $("wer").className = "wer";
    return;
  }
  if (!state.transcript.trim()) {
    $("wer").textContent = "No transcript yet.";
    $("wer").className = "wer";
    return;
  }
  const percent = (result.errors / result.reference) * 100;
  const correct = Math.max(0, result.reference - result.errors);
  $("wer").className = "wer " + (percent <= 10 ? "good" : percent <= 25 ? "ok" : "bad");
  $("wer").textContent =
    `Word error rate ${percent.toFixed(1)}% · ${correct}/${result.reference} words correct · ` +
    `${result.errors} edits for ${result.hypothesis} spoken words`;
}

$("record").addEventListener("click", startRecording);
$("stop").addEventListener("click", stopRecording);
$("file").addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) transcribeBlob(file, file.name);
  event.target.value = "";
});
$("sample").addEventListener("click", async () => {
  try {
    const response = await fetch("/sample.wav");
    if (!response.ok) throw new Error("sample clip is missing");
    transcribeBlob(await response.blob(), "sample.wav");
  } catch (error) {
    showError(error.message);
  }
});
$("reference").addEventListener("input", updateWer);
$("copy").addEventListener("click", async () => {
  if (!state.transcript) return;
  await navigator.clipboard.writeText(state.transcript);
  $("copy").textContent = "Copied";
  setTimeout(() => ($("copy").textContent = "Copy"), 1200);
});
$("clear").addEventListener("click", () => {
  clearOutput();
  $("segments").innerHTML = '<p class="empty">Nothing yet. Record, upload a file, or use the sample.</p>';
});

checkHealth();
