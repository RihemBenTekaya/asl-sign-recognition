"use strict";

const $ = (id) => document.getElementById(id);
const label = (s) => s.replace(/_/g, " ");
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const STATES = {
  "REPOS": ["Repos (mains baissées)", ""],
  "REMPLISSAGE": ["Initialisation…", ""],
  "SIGNE EN COURS": ["Signe en cours", "signing"],
  "MOT VALIDE": ["Mot validé", "accepted"],
};
const HAND_LINKS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_LINKS = [[11,12],[11,13],[13,15],[12,14],[14,16]];

let info = null;
let ws = null;
let stream = null;
let tab = "live";
let lastSent = 0;
let lastReply = 0;
let fps = 0;
let text = "";
let toastTimer = null;
const practice = { target: null, score: 0 };
const video = $("video");
const overlay = $("overlay");
const capture = document.createElement("canvas");

/* ------------------------------------------------------------ démarrage */
async function init() {
  info = await (await fetch("/api/info")).json();
  for (const m of info.models) $("model").add(new Option(m.toUpperCase(), m));
  $("model").value = info.models.includes(info.default_model) ? info.default_model : info.models[0];
  $("threshold").value = info.threshold;
  $("stable").value = info.min_stable;
  showSliders();
  $("tip").textContent = info.tip;
  for (const g of info.guide) {
    const card = el("div", { className: "sign" }, el("b", { textContent: label(g.sign) }), el("p", { textContent: g.description }));
    card.dataset.sign = g.sign;
    $("guide").append(card);
  }
  renderComparison();
  renderSentence([], "");
  nextTarget();
}

/* ------------------------------------------------------------ onglets */
$("tabs").addEventListener("click", (e) => {
  const name = e.target.dataset.tab;
  if (!name) return;
  tab = name;
  for (const b of $("tabs").children) b.classList.toggle("active", b === e.target);
  const cam = name === "live" || name === "practice";
  $("cam-view").hidden = !cam;
  $("video-view").hidden = name !== "video";
  $("models-view").hidden = name !== "models";
  $("practice-card").hidden = name !== "practice";
  $("sentence-card").hidden = name !== "live";
  if (!cam) stopCamera();
});

/* ------------------------------------------------------------ caméra */
async function startCamera() {
  $("start").disabled = true;
  $("cam-message").textContent = "Chargement de la caméra et du modèle…";
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
  } catch (err) {
    stopCamera();
    $("cam-message").textContent = "Caméra inaccessible : autorisez-la dans le navigateur et fermez les autres applications qui l'utilisent.";
    return;
  }
  video.srcObject = stream;
  await video.play();
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws?model=${encodeURIComponent($("model").value)}`);
  ws = socket;
  socket.onmessage = (e) => {
    if (socket !== ws) return;
    const data = JSON.parse(e.data);
    if (data.ready) {
      $("placeholder").hidden = true;
      $("stop").hidden = false;
      renderSentence([], "");
      sendSettings();
    } else if (!data.error) {
      render(data);
    }
    sendFrame();
  };
  socket.onclose = () => {
    if (socket !== ws) return;
    stopCamera();
    $("cam-message").textContent = "Connexion au serveur perdue.";
  };
}

/* Une image à la fois : on attend la réponse avant d'envoyer la suivante (30 FPS max). */
function sendFrame() {
  const socket = ws;
  const wait = Math.max(0, 1000 / 30 - (performance.now() - lastSent));
  setTimeout(() => {
    if (!socket || socket !== ws || socket.readyState !== WebSocket.OPEN) return;
    if (!video.videoWidth) return sendFrame();
    lastSent = performance.now();
    capture.width = Math.min(640, video.videoWidth);
    capture.height = Math.round(capture.width * video.videoHeight / video.videoWidth);
    capture.getContext("2d").drawImage(video, 0, 0, capture.width, capture.height);
    capture.toBlob((blob) => { if (socket === ws && socket.readyState === WebSocket.OPEN) socket.send(blob); }, "image/jpeg", 0.8);
  }, wait);
}

function stopCamera() {
  const socket = ws;
  ws = null;
  socket?.close();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  $("placeholder").hidden = false;
  $("stop").hidden = true;
  $("start").disabled = false;
  $("cam-message").textContent = "Activez la caméra pour commencer";
  $("state").textContent = "Caméra arrêtée";
  $("state").className = "pill";
  $("fps").textContent = "– FPS";
  highlight(null, null);
}

const send = (msg) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg)); };
const sendSettings = () => send({ cmd: "settings", threshold: +$("threshold").value, min_stable: +$("stable").value });
function showSliders() {
  $("thr-val").textContent = `${Math.round($("threshold").value * 100)} %`;
  $("stable-val").textContent = $("stable").value;
}

/* ------------------------------------------------------------ affichage */
function render(data) {
  const now = performance.now();
  if (lastReply) fps = fps * 0.9 + (1000 / Math.max(now - lastReply, 1)) * 0.1;
  lastReply = now;
  $("fps").textContent = `${Math.round(fps)} FPS`;
  const [name, cls] = STATES[data.state] || [data.state, ""];
  $("state").textContent = name;
  $("state").className = `pill ${cls}`;
  drawSkeleton(data.landmarks);
  renderBars(data.top);
  renderSentence(data.events, data.text);
  const current = data.state === "SIGNE EN COURS" && data.top[0]?.sign !== "nothing" ? data.top[0]?.sign : null;
  highlight(current, data.emitted);
  if (data.emitted) accept(data.emitted);
  if (tab === "practice") updatePractice(data);
}

function drawSkeleton({ pose, left, right }) {
  overlay.width = capture.width;
  overlay.height = capture.height;
  if (!$("skeleton").checked) return;
  const g = overlay.getContext("2d");
  const xy = (p) => [(1 - p[0]) * overlay.width, p[1] * overlay.height]; // vue miroir
  const draw = (points, links, color, dots) => {
    if (!points.length) return;
    g.strokeStyle = g.fillStyle = color;
    g.lineWidth = 2;
    for (const [a, b] of links) {
      g.beginPath(); g.moveTo(...xy(points[a])); g.lineTo(...xy(points[b])); g.stroke();
    }
    for (const i of dots) { g.beginPath(); g.arc(...xy(points[i]), 3, 0, 2 * Math.PI); g.fill(); }
  };
  draw(pose, POSE_LINKS, "#ffffff", [11, 12, 13, 14, 15, 16]);
  draw(left, HAND_LINKS, "#ff7a66", [...Array(21).keys()]);
  draw(right, HAND_LINKS, "#ffc233", [...Array(21).keys()]);
}

function renderBars(top) {
  if (!top.length) return;
  $("bars").replaceChildren(...top.map(({ sign, p }) => {
    const fill = el("i");
    fill.style.width = `${p * 100}%`;
    return el("div", { className: "bar" }, el("span", { textContent: label(sign) }),
      el("div", { className: "track" }, fill), el("span", { textContent: `${Math.round(p * 100)}%` }));
  }));
}

function renderSentence(events, sentence) {
  text = sentence;
  $("text").textContent = sentence || "Faites un signe…";
  $("text").classList.toggle("empty", !sentence);
  $("chips").replaceChildren(...events.map((e) =>
    el("span", { className: "chip", textContent: label(e.gloss).toUpperCase(), title: `Confiance ${Math.round(e.confidence * 100)} %` })));
}

function highlight(current, accepted) {
  for (const card of $("guide").children) {
    card.classList.toggle("current", card.dataset.sign === current);
    if (card.dataset.sign === accepted) {
      card.classList.add("accepted");
      setTimeout(() => card.classList.remove("accepted"), 1500);
    }
  }
}

function accept(sign) {
  $("toast").textContent = label(sign);
  $("toast").classList.add("show");
  $("stage").classList.add("flash");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $("toast").classList.remove("show");
    $("stage").classList.remove("flash");
  }, 1200);
  if (tab === "live" && $("autospeak").checked) speak(label(sign));
}

function speak(sentence) {
  if (!sentence || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(sentence);
  u.lang = "en-US";
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

/* ------------------------------------------------------------ entraînement */
function nextTarget() {
  const others = info.guide.filter((g) => g.sign !== practice.target);
  const pick = others[Math.floor(Math.random() * others.length)];
  practice.target = pick.sign;
  $("target").textContent = label(pick.sign);
  $("target-desc").textContent = pick.description;
  $("target-bar").style.width = "0";
}

function updatePractice(data) {
  const match = data.top.find((t) => t.sign === practice.target);
  $("target-bar").style.width = `${(match?.p || 0) * 100}%`;
  if (!data.emitted) return;
  if (data.emitted === practice.target) {
    practice.score += 1;
    $("score").textContent = `${practice.score} réussi${practice.score > 1 ? "s" : ""}`;
    $("feedback").textContent = "Bravo ! Signe suivant.";
    nextTarget();
    send({ cmd: "clear" });
  } else {
    $("feedback").textContent = `Reconnu : « ${label(data.emitted)} ». Réessayez.`;
  }
}

/* ------------------------------------------------------------ contrôles */
$("start").onclick = startCamera;
$("stop").onclick = stopCamera;
$("skip").onclick = () => { nextTarget(); $("feedback").textContent = "À vous !"; };
$("model").onchange = () => { if (stream) { stopCamera(); startCamera(); } };
$("threshold").oninput = $("stable").oninput = () => { showSliders(); sendSettings(); };
$("speak").onclick = () => speak(text);
$("copy").onclick = () => navigator.clipboard.writeText(text);
$("undo").onclick = () => send({ cmd: "undo" });
$("clear").onclick = () => { send({ cmd: "clear" }); renderSentence([], ""); };

/* ------------------------------------------------------------ analyse vidéo */
let file = null;
function chooseFile(f) {
  if (!f) return;
  file = f;
  $("file-name").textContent = f.name;
  $("analyze").disabled = false;
}
$("file").onchange = (e) => chooseFile(e.target.files[0]);
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  chooseFile(e.dataTransfer.files[0]);
};

$("upload-form").onsubmit = async (e) => {
  e.preventDefault();
  const analyzed = file;
  const body = new FormData();
  body.append("video", analyzed);
  body.append("model", $("model").value);
  body.append("threshold", $("threshold").value);
  body.append("reference", $("reference").value);
  const bar = $("job-progress");
  $("analyze").disabled = true;
  $("job-error").textContent = "";
  $("results").hidden = true;
  bar.hidden = false;
  bar.firstElementChild.style.width = "0";
  try {
    const response = await fetch("/api/analyze", { method: "POST", body });
    const started = await response.json();
    if (!response.ok) throw new Error(started.detail || "Envoi impossible");
    for (;;) {
      await new Promise((r) => setTimeout(r, 500));
      const job = await (await fetch(`/api/jobs/${started.job}`)).json();
      if (job.error || job.detail) throw new Error(job.error || job.detail);
      if (job.result) { showResults(job.result, analyzed); break; }
      bar.firstElementChild.style.width = `${job.progress * 100}%`;
    }
  } catch (err) {
    $("job-error").textContent = err.message;
  }
  bar.hidden = true;
  $("analyze").disabled = false;
};

function showResults(r, source) {
  $("results").hidden = false;
  const stats = [["Signes reconnus", r.events.length], ["FPS de traitement", r.fps], ["Mains détectées", `${Math.round(r.hands * 100)} %`]];
  if (r.wer !== null) stats.push(["Taux d'erreur (WER)", r.wer]);
  $("stats").replaceChildren(...stats.map(([name, value]) =>
    el("div", { className: "stat" }, el("span", { className: "muted", textContent: name }), el("b", { textContent: value }))));
  const player = $("player");
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(source);
  $("result-text").textContent = r.text || "Aucun signe reconnu";
  $("timeline").replaceChildren(...r.events.map((ev) => {
    const button = el("button", { type: "button", onclick: () => { player.currentTime = ev.start; player.play(); } },
      el("span", { textContent: `${ev.end.toFixed(1)} s · ${label(ev.gloss).toUpperCase()}` }),
      el("span", { className: "muted", textContent: `${Math.round(ev.confidence * 100)} %` }));
    return el("li", {}, button);
  }));
  drawChart(r);
}

function drawChart({ times, tracks }) {
  const names = Object.keys(tracks);
  if (!names.length || times.length < 2) {
    $("chart").replaceChildren(el("p", { className: "muted", textContent: "Aucun signe au-dessus de 30 % de confiance." }));
    return;
  }
  const W = 1000, H = 240, L = 36, B = 20, end = times[times.length - 1] || 1;
  const x = (t) => L + (t / end) * (W - L - 10);
  const y = (p) => 8 + (1 - p) * (H - B - 8);
  const color = (i) => `hsl(${(i * 137) % 360} 60% 48%)`;
  const grid = [0, 0.5, 1].map((p) =>
    `<line x1="${L}" x2="${W - 10}" y1="${y(p)}" y2="${y(p)}" stroke="#f2dfd4"/><text x="0" y="${y(p) + 4}">${p * 100}%</text>`).join("");
  const lines = names.map((n, i) =>
    `<polyline fill="none" stroke="${color(i)}" stroke-width="2" points="${tracks[n].map((p, j) => `${x(times[j])},${y(p)}`).join(" ")}"/>`).join("");
  $("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${lines}<text x="${L}" y="${H - 4}">0 s</text><text x="${W - 50}" y="${H - 4}">${end.toFixed(1)} s</text></svg>`;
  $("chart").append(el("div", { className: "legend" }, ...names.map((n, i) => {
    const dot = el("i");
    dot.style.background = color(i);
    return el("span", {}, dot, label(n));
  })));
}

/* ------------------------------------------------------------ modèles */
function renderComparison() {
  const rows = info.comparison;
  if (!rows.length) {
    $("comparison").textContent = "Aucun résultat (lancez scripts/compare_models.py).";
    return;
  }
  const best = Math.max(...rows.map((r) => r.accuracy));
  const head = el("tr", {}, ...["Modèle", "Accuracy", "F1 macro", "Top-3", "Latence CPU", "Paramètres"].map((h) => el("th", { textContent: h })));
  const body = rows.map((r) => {
    const fill = el("i");
    fill.style.width = `${r.accuracy * 100}%`;
    return el("tr", { className: r.accuracy === best ? "best" : "" },
      el("td", { textContent: r.model.toUpperCase() }),
      el("td", {}, `${(r.accuracy * 100).toFixed(1)} %`, el("div", { className: "track" }, fill)),
      el("td", { textContent: r.macro_f1.toFixed(3) }),
      el("td", { textContent: `${(r.top3_accuracy * 100).toFixed(1)} %` }),
      el("td", { textContent: `${r.latency_ms.toFixed(2)} ms` }),
      el("td", { textContent: r.n_params.toLocaleString("fr-FR") }));
  });
  $("comparison").replaceChildren(el("table", {}, head, ...body));
}

init();
