// Demo page: loads the vocabulary and both ONNX models, then classifies whatever is typed.
(function () {
  "use strict";
  const LABELS = ["negative", "neutral", "positive"];
  const NAMES = { rnn: "Plain RNN", lstm: "LSTM" };
  const $ = (id) => document.getElementById(id);
  const pct = (x) => (100 * x).toFixed(0) + "%";
  const fmt = (x, d = 3) => Number(x).toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // ---------- theme toggle
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });

  // ---------- models
  ort.env.wasm.wasmPaths = new URL("lib/onnxruntime-web-1.20.1/", location.href).href;
  ort.env.wasm.numThreads = 1;
  let vocab = null, maxLen = 100;
  const sessions = {};

  async function loadModels() {
    const v = await fetch("models/vocab.json").then((r) => r.json());
    vocab = {};
    v.itos.forEach((w, i) => { vocab[w] = i; });
    maxLen = v.max_len || 100;
    for (const cell of ["rnn", "lstm"]) {
      sessions[cell] = await ort.InferenceSession.create(`models/${cell}.onnx`, { executionProviders: ["wasm"] });
    }
  }

  async function classify(text) {
    const tokens = ReviewText.tokenize(ReviewText.maskPrivate(text));
    const ids = ReviewText.encode(tokens, vocab, maxLen);
    const input = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
    const out = {};
    for (const cell of ["rnn", "lstm"]) {
      const res = await sessions[cell].run({ ids: input });
      out[cell] = Array.from(res.probs.data);
    }
    const unknown = tokens.slice(0, maxLen).filter((t) => !(t in vocab)).length;
    return { out, tokens, unknown, language: ReviewText.languageOf(tokens) };
  }

  function show(cell, probs) {
    const box = $("out-" + cell);
    const best = probs.indexOf(Math.max(...probs));
    const v = box.querySelector('[data-slot="verdict"]');
    v.textContent = LABELS[best];
    v.style.color = `var(--${LABELS[best].slice(0, 3)})`;
    box.querySelector('[data-slot="bars"]').innerHTML = LABELS.map((l, i) =>
      `<div class="bar-row"><span>${l}</span><span class="track"><span class="fill ${l}" style="width:${(100 * probs[i]).toFixed(1)}%"></span></span><span class="pct">${pct(probs[i])}</span></div>`).join("");
  }

  async function run() {
    const text = $("review").value.trim();
    if (!text || !sessions.lstm) return;
    const r = await classify(text);
    show("rnn", r.out.rnn);
    show("lstm", r.out.lstm);
    const n = Math.min(r.tokens.length, maxLen);
    $("meta").textContent = `${n} token${n === 1 ? "" : "s"} read` +
      (r.unknown ? `, ${r.unknown} not in the training vocabulary` : "") +
      ` · looks like ${r.language === "roman_urdu" ? "Roman Urdu" : "English"}` +
      (r.tokens.length > maxLen ? ` · only the first ${maxLen} tokens are used` : "");
  }

  $("go").addEventListener("click", run);
  $("review").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(); });

  // ---------- page data
  function fill(d) {
    const m = d.metrics, s = d.summary;
    const set = (k, v) => document.querySelectorAll(`[data-k="${k}"]`).forEach((el) => { el.textContent = v; });
    set("reviews", s.reviews.toLocaleString("en-US"));
    set("apps", s.apps);
    set("rnn_f1", fmt(m.rnn.macro_f1, 2));
    set("lstm_f1", fmt(m.lstm.macro_f1, 2));
    set("test_size", m.test_size.toLocaleString("en-US"));
    set("ru_share", (100 * s.languages.roman_urdu / s.reviews).toFixed(1) + "%");

    // chips
    $("chips").innerHTML = d.chips.map((c) => `<button class="chip" type="button">${esc(c)}</button>`).join("");
    $("chips").querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => { $("review").value = b.textContent; run(); }));

    // metrics table
    const rows = [
      ["Accuracy", "accuracy"], ["Macro-F1 (main score)", "macro_f1"],
      ["F1 negative", (x) => x.per_class.negative.f1], ["F1 neutral", (x) => x.per_class.neutral.f1],
      ["F1 positive", (x) => x.per_class.positive.f1],
      ["Macro-F1, reviews with a negation word", (x) => x.negation_reviews.macro_f1],
      ["Macro-F1, Roman Urdu reviews", (x) => x.by_language.roman_urdu.macro_f1],
      ["Macro-F1, reviews over 50 tokens", (x) => x.by_length["51+"].macro_f1],
    ];
    const val = (cell, g) => (typeof g === "string" ? m[cell][g] : g(m[cell]));
    let html = `<thead><tr><th>Test set (${m.test_size.toLocaleString("en-US")} reviews)</th><th class="num rnn-ink">Plain RNN</th><th class="num lstm-ink">LSTM</th></tr></thead><tbody>`;
    for (const [name, g] of rows) {
      const a = val("rnn", g), b = val("lstm", g);
      html += `<tr><td>${name}</td><td class="num${a > b ? " win" : ""}">${fmt(a)}</td><td class="num${b > a ? " win" : ""}">${fmt(b)}</td></tr>`;
    }
    html += `<tr><td>Trainable parameters</td><td class="num">${m.rnn.params.toLocaleString("en-US")}</td><td class="num">${m.lstm.params.toLocaleString("en-US")}</td></tr>`;
    html += `<tr><td>Best epoch / epochs run</td><td class="num">${m.rnn.best_epoch} / ${m.rnn.epochs_run}</td><td class="num">${m.lstm.best_epoch} / ${m.lstm.epochs_run}</td></tr>`;
    html += `<tr><td>Seconds per epoch (1 CPU thread)</td><td class="num">${fmt(m.rnn.seconds_per_epoch, 0)}</td><td class="num">${fmt(m.lstm.seconds_per_epoch, 0)}</td></tr></tbody>`;
    $("metrics").innerHTML = html;

    // findings
    $("findings").innerHTML = d.findings.map((f) =>
      `<section><h3 class="${f.cell}-ink">${esc(f.title)}</h3><ul>${f.points.map((p) => `<li>${esc(p)}</li>`).join("")}</ul></section>`).join("");

    // examples
    const groups = ["all", ...new Set(d.examples.map((e) => e.group))];
    $("exfilter").innerHTML = groups.map((g, i) => `<button type="button" aria-pressed="${i === 0}" data-g="${esc(g)}">${esc(g)}</button>`).join("");
    const draw = (g) => {
      $("exlist").innerHTML = d.examples.filter((e) => g === "all" || e.group === g).map((e) => {
        const tag = (cell) => `<span class="tag ${cell}-ink"><b>${NAMES[cell]}:</b> <span class="${e[cell].label === e.label ? "ok" : "no"}">${e[cell].label} ${pct(e[cell].conf)}</span></span>`;
        return `<li><p class="ex-text">“${esc(e.text)}”</p><div class="ex-tags"><span class="tag"><b>Stars say:</b> ${e.label}</span>${tag("rnn")}${tag("lstm")}<span class="tag">${e.language === "roman_urdu" ? "Roman Urdu" : "English"}</span></div></li>`;
      }).join("");
    };
    $("exfilter").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      $("exfilter").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      draw(b.dataset.g);
    }));
    draw("all");

    // data
    $("steps").innerHTML = d.steps.map((x) => `<li>${esc(x)}</li>`).join("");
    const sp = d.summary.splits;
    $("splittable").innerHTML = `<thead><tr><th>Split</th><th class="num">Negative</th><th class="num">Neutral</th><th class="num">Positive</th><th class="num">Total</th></tr></thead><tbody>` +
      ["train", "val", "test"].map((k) => {
        const r = sp[k], t = r.negative + r.neutral + r.positive;
        return `<tr><td>${k === "val" ? "validation" : k}</td><td class="num">${r.negative.toLocaleString("en-US")}</td><td class="num">${r.neutral.toLocaleString("en-US")}</td><td class="num">${r.positive.toLocaleString("en-US")}</td><td class="num">${t.toLocaleString("en-US")}</td></tr>`;
      }).join("") + "</tbody>";

    // links
    $("linklist").innerHTML = d.links.map((l) => `<li><span>${esc(l.label)}</span>${l.url ? `<a href="${esc(l.url)}">${esc(l.text || l.url)}</a>` : `<span class="soon">${esc(l.text)}</span>`}</li>`).join("");
    $("linkedin").textContent = d.linkedin_note;
  }

  fetch("data/site.json").then((r) => r.json()).then(fill).catch(() => {});
  loadModels().then(() => {
    $("status").textContent = "Both models loaded. Ctrl+Enter also works.";
    run();
  }).catch((err) => {
    $("status").textContent = "The models could not load in this browser: " + err.message;
    $("go").disabled = true;
  });
})();
