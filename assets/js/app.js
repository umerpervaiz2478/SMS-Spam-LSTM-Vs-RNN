// SMS Spam Detector — in-browser inference with TensorFlow.js.
// Preprocessing mirrors training/train_sms.py exactly: same cleaning,
// same vocabulary, pre-padding to the same sequence length.

let CONFIG = null;
const models = {};

function cleanText(text) {
  text = String(text).normalize("NFKC").toLowerCase();
  text = text.replace(/https?:\/\/\S+|www\.\S+/g, " ");
  text = text.replace(/\S+@\S+/g, " ");
  text = text.replace(/<[^>]+>/g, " ");
  text = text.replace(/[^a-z\s]/g, " ");
  text = text.replace(/(.)\1{2,}/g, "$1"); // freeee -> free
  return text.split(/\s+/).filter(Boolean).join(" ");
}

function encode(cleaned) {
  const words = cleaned.split(/\s+/).filter(Boolean);
  let known = 0;
  const ids = words.map((w) => {
    const idx = CONFIG.wordIndex[w];
    if (idx !== undefined && idx < 10000) { known++; return idx; }
    return 1; // <OOV>
  });
  const trimmed = ids.slice(0, CONFIG.maxLen);              // truncating = post
  const padded = new Array(CONFIG.maxLen - trimmed.length)  // padding = pre
    .fill(0).concat(trimmed);
  return { padded, known, total: words.length };
}

async function loadModels() {
  const status = document.getElementById("modelStatus");
  try {
    CONFIG = await (await fetch("models/config.json")).json();
    for (const kind of ["rnn", "lstm"]) {
      models[kind] = await tf.loadLayersModel(`models/${kind}/model.json`);
    }
    const btn = document.getElementById("check");
    btn.disabled = false;
    document.getElementById("runTests").disabled = false;
    status.classList.add("ready");
    status.innerHTML = "<i></i>Models ready";
    renderExamples();
  } catch (err) {
    status.innerHTML = "<i></i>Failed to load models";
    console.error(err);
  }
}

function renderExamples() {
  const chips = document.getElementById("chips");
  chips.innerHTML = "";
  for (const ex of CONFIG.examples) {
    const b = document.createElement("button");
    b.className = "chip";
    b.innerHTML =
      `<span class="tag ${ex.true_label}">${ex.true_label.toUpperCase()}</span>` +
      ex.text.replace(/</g, "&lt;");
    b.addEventListener("click", () => {
      const box = document.getElementById("sms");
      box.value = ex.text;
      updateCounter();
      predict();
    });
    chips.appendChild(b);
  }
}

function renderBars(elId, probSpam) {
  const rows = [
    ["Spam", probSpam, "fill-spam"],
    ["Ham", 1 - probSpam, "fill-ham"],
  ];
  document.getElementById(elId).innerHTML = rows.map(([name, p, cls]) =>
    `<div class="bar-row"><span>${name}</span>
       <div class="bar-track"><div class="bar-fill ${cls}"
         style="width:${(p * 100).toFixed(1)}%"></div></div>
       <span class="pct">${(p * 100).toFixed(1)}%</span></div>`).join("");
}

async function predict() {
  const raw = document.getElementById("sms").value;
  const cleaned = cleanText(raw);
  const box = document.getElementById("cleaned");
  box.hidden = false;
  if (!cleaned) {
    box.textContent = "Type a message first — there is nothing to analyze yet.";
    return;
  }
  const { padded, known, total } = encode(cleaned);
  box.innerHTML =
    `<b>What the models see</b> (after cleaning): <code>${cleaned.replace(/</g, "&lt;")}</code>` +
    `<br><b>${total}</b> words · <b>${known}</b> recognized · <b>${total - known}</b> unknown (OOV)`;

  const input = tf.tensor2d([padded], [1, CONFIG.maxLen], "int32");
  for (const kind of ["rnn", "lstm"]) {
    const out = models[kind].predict(input);
    const probSpam = (await out.data())[0];
    out.dispose();
    const isSpam = probSpam >= 0.5;
    const verdict = document.getElementById(`${kind}-verdict`);
    verdict.textContent = isSpam ? "SPAM" : "HAM";
    verdict.className = `verdict ${isSpam ? "spam" : "ham"}`;
    void verdict.offsetWidth; // restart the pop animation
    verdict.classList.add("pop");
    document.getElementById(`${kind}-conf`).textContent =
      `Confidence ${(isSpam ? probSpam : 1 - probSpam) * 100 >= 99.95
        ? ">99.9"
        : ((isSpam ? probSpam : 1 - probSpam) * 100).toFixed(1)}% · P(spam) = ${probSpam.toFixed(4)}`;
    renderBars(`${kind}-bars`, probSpam);
  }
  input.dispose();
}

async function runTests() {
  const btn = document.getElementById("runTests");
  btn.classList.add("running");
  btn.querySelector("span").textContent = "Running…";

  const cases = CONFIG.testCases;
  const inputs = cases.map((c) => encode(cleanText(c.text)).padded);
  const batch = tf.tensor2d(inputs, [inputs.length, CONFIG.maxLen], "int32");
  const probs = {};
  for (const kind of ["rnn", "lstm"]) {
    const out = models[kind].predict(batch);
    probs[kind] = (await out.array()).map((r) => r[0]);
    out.dispose();
  }
  batch.dispose();

  const scores = { rnn: 0, lstm: 0 };
  const rows = cases.map((c, i) => {
    const cell = (kind) => {
      const p = probs[kind][i];
      const pred = p >= 0.5 ? "spam" : "ham";
      const ok = pred === c.true_label;
      if (ok) scores[kind]++;
      return `<span class="pred ${ok ? "ok" : "no"}">
                <span class="mark">${ok ? "✓" : "✗"}</span>${pred.toUpperCase()}
                <span class="prob">${(p * 100).toFixed(1)}%</span></span>`;
    };
    return `<tr class="reveal" data-i="${i}" style="animation-delay:${i * 55}ms">
      <td class="num">${i + 1}</td>
      <td class="msg">${c.text.replace(/</g, "&lt;")}</td>
      <td><span class="true-tag ${c.true_label}">${c.true_label.toUpperCase()}</span></td>
      <td>${cell("rnn")}</td>
      <td>${cell("lstm")}</td>
    </tr>`;
  }).join("");

  document.getElementById("testRows").innerHTML = rows;
  document.getElementById("testTable").hidden = false;

  const summary = document.getElementById("testSummary");
  summary.hidden = false;
  summary.innerHTML = `
    <div class="score-pill"><span class="who blue">SimpleRNN</span>
      <span class="score">${scores.rnn}<small> / ${cases.length} correct</small></span></div>
    <div class="score-pill"><span class="who teal">LSTM</span>
      <span class="score">${scores.lstm}<small> / ${cases.length} correct</small></span></div>`;

  document.querySelectorAll("#testRows tr").forEach((row) => {
    row.addEventListener("click", () => {
      const box = document.getElementById("sms");
      box.value = cases[Number(row.dataset.i)].text;
      updateCounter();
      predict();
      document.querySelector(".analyzer").scrollIntoView({ behavior: "smooth" });
    });
  });

  btn.classList.remove("running");
  btn.querySelector("span").textContent = "Run All Tests Again";
}

function updateCounter() {
  const n = document.getElementById("sms").value.length;
  document.getElementById("counter").textContent =
    `${n} character${n === 1 ? "" : "s"}`;
}

document.getElementById("check").addEventListener("click", predict);
document.getElementById("runTests").addEventListener("click", runTests);

// Mobile navbar toggle
const navToggle = document.getElementById("navToggle");
const navLinks = document.getElementById("navLinks");
navToggle.addEventListener("click", () => {
  const open = navLinks.classList.toggle("open");
  navToggle.classList.toggle("open", open);
  navToggle.setAttribute("aria-expanded", String(open));
});
navLinks.querySelectorAll("a").forEach((a) =>
  a.addEventListener("click", () => {
    navLinks.classList.remove("open");
    navToggle.classList.remove("open");
    navToggle.setAttribute("aria-expanded", "false");
  }));
document.getElementById("sms").addEventListener("input", updateCounter);
document.getElementById("sms").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) predict();
});

updateCounter();
loadModels();
