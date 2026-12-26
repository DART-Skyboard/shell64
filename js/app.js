(function () {
  const $ = (id) => document.getElementById(id);
  const R = window.AshRadian;

  function show(mode) {
    $("weight").hidden = mode !== "weight";
    $("reflex").hidden = mode !== "reflex";
    $("mode-weight").setAttribute("aria-pressed", String(mode === "weight"));
    $("mode-reflex").setAttribute("aria-pressed", String(mode === "reflex"));
    document.querySelectorAll("[data-mode]").forEach((b) => { b.classList.toggle("active", b.dataset.mode === mode); b.setAttribute("aria-pressed", String(b.dataset.mode === mode)); });
    if (views[mode]) stage(Object.assign({}, views[mode], { op: "mode", user: booted }));
  }

  // What the stage shows (js/stage.js): the latest result of each calculator. Stays on this page.
  const views = {};
  function stage(v) { window.dispatchEvent(new CustomEvent("s64:view", { detail: v })); }
  function setView(v) {
    views[v.mode] = v;
    const showing = $(v.mode).hidden === false;
    if (showing) stage(Object.assign({ user: booted }, v));
  }
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => show(b.dataset.mode)));
  $("mode-weight").addEventListener("click", () => show("weight"));
  $("mode-reflex").addEventListener("click", () => show("reflex"));

  // LEATR activity: every user calculation is announced as a `shell64:calc` window event
  // (numbers and op names only, never prompt text). js/leatr-beacon.js relays it to Autumn.
  let booted = false;
  function emit(op, mode, stats) {
    if (!booted) return; // the page's own first render is not a user calculation
    try { window.dispatchEvent(new CustomEvent("shell64:calc", { detail: { op: op, mode: mode, stats: stats || {}, ts: Date.now() } })); } catch (e) {}
  }

  // Spoken result for screen readers, once typing settles.
  let sayTimer = 0;
  function say(text) { if (!booted) return; clearTimeout(sayTimer); sayTimer = setTimeout(() => { $("say").textContent = text; }, 700); }

  const BASE = { FP64: 64, FP32: 32, FP16: 16, BF16: 16, INT8: 8 };

  function num(id) {
    const n = Number($("w-" + id).value);
    return Number.isFinite(n) && n > 0 ? n : 0;
  }

  function formatBytes(bytes) {
    if (!(bytes > 0)) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"];
    let value = bytes;
    let i = 0;
    while (value >= 1000 && i < units.length - 1) {
      value /= 1000;
      i += 1;
    }
    const digits = value >= 100 ? 1 : 2;
    return value.toFixed(digits) + " " + units[i];
  }

  function bitsLabel(bits) {
    if (!Number.isFinite(bits)) return "—";
    return bits.toLocaleString(undefined, { maximumFractionDigits: 0 });
  }

  function weight() {
    const params = num("params");
    const qBits = num("qbits");
    const baseBits = BASE[$("w-base").value] || 32;
    const group = Math.max(0, Math.floor(Number($("w-group").value) || 0));
    const scale = Math.max(0, Number($("w-scale").value) || 0);
    const zp = Math.max(0, Number($("w-zp").value) || 0);
    const extra = Math.max(0, Number($("w-extra").value) || 0);
    const overheadBits = Math.max(0, Number($("w-over").value) || 0) * 1024 * 1024 * 8;
    const groups = group > 0 ? Math.ceil(params / group) : 0;
    const payload = params * qBits;
    const scaleBits = groups * scale;
    const zpBits = groups * zp;
    const extraBits = groups * extra;
    const total = payload + scaleBits + zpBits + extraBits + overheadBits;
    const dense = params * baseBits;
    const ratio = total > 0 ? dense / total : 0;
    const saved = dense > 0 ? (1 - total / dense) * 100 : 0;
    const effective = params > 0 ? total / params : 0;
    const metaShare = total > 0 ? ((total - payload) / total) * 100 : 0;

    $("s-quant").textContent = formatBytes(total / 8);
    $("s-dense").textContent = formatBytes(dense / 8);
    $("s-ratio").textContent = (Number.isFinite(ratio) ? ratio : 0).toFixed(4) + "×";
    $("s-saved").textContent = (Number.isFinite(saved) ? saved : 0).toFixed(4) + "%";

    const rows = [
      ["Quantized parameters", params, qBits, payload, formatBytes(payload / 8)],
      ["Group scales", groups, scale, scaleBits, formatBytes(scaleBits / 8)],
      ["Group zero points", groups, zp, zpBits, formatBytes(zpBits / 8)],
      ["Extra group metadata", groups, extra, extraBits, formatBytes(extraBits / 8)],
      ["Model overhead", 1, overheadBits, overheadBits, formatBytes(overheadBits / 8)],
    ];
    $("w-rows").replaceChildren();
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      row.forEach((cell, i) => {
        const td = document.createElement("td");
        td.textContent = i === 4 ? String(cell) : (i === 1 || i === 2 || i === 3 ? bitsLabel(cell) : String(cell));
        tr.appendChild(td);
      });
      $("w-rows").appendChild(tr);
    });
    $("s-eff").textContent = effective.toFixed(3) + " bits";
    $("s-meta").textContent = metaShare.toFixed(4) + "%";
    const gTerm = group > 0 ? "groups × (" + scale + " scale + " + zp + " zero-point + " + extra + " extra)" : "0";
    $("w-formula").textContent = "Total bits = parameters × " + qBits + " + " + gTerm + " + overhead. Groups = " + bitsLabel(groups) + ".";
    convert(params);
    const file = fileCompare(params);
    emit(weight.op || "weight", "weight", { params: params, qbits: qBits, baseBits: baseBits, group: group,
      quantBytes: Math.round(total / 8), denseBytes: Math.round(dense / 8), ratio: Number(ratio.toFixed(4)),
      precision: Number($("c-prec").value) || 1, shellBytes: Math.round(file.out) });
    weight.op = null;
  }

  /* The download against its exact condensed conversion (.s64c). bits = original bits per weight, block scales included.
     share = converted / original, low..high = the spread seen. All from converting Ergo: tools/transmute/SPEC.md sections 7, 10, 12
     and group_report.json. bf16: five BF16 groups, 1.950 GB -> 1.300 GB. mx4: whole expert shards, 0.82 for layers 3-5 and 0.70 for
     layer 1. f32: stored directly, 33-bit states for 32-bit values. ergo: 626.1 GB, projected 500-520 GB. */
  const FILES = {
    bf16: { name: "BF16", bits: 16, share: 0.666, low: 0.657, high: 0.704, states: "about 6,000", on: "1.95 GB of attention and feed-forward weights",
      why: "BF16 has 65,536 possible values, but a layer uses only about 6,000 of them, and some far more than others." },
    mx4: { name: "MXFP4", bits: 4.25, share: 0.82, low: 0.70, high: 0.82, states: "15 + scales", on: "expert layers, 9.71 GB each",
      why: "4-bit weights are already packed tightly, so there is less left to remove. Layers differ: the first expert layer reached 0.70, the next three 0.82." },
    f32: { name: "FP32", bits: 32, share: 33 / 32, low: 33 / 32, high: 33 / 32, states: "almost all", on: "embeddings and norms",
      why: "Full-precision weights almost never repeat, so there is nothing to store once. An exact Shell 64 copy is about 3% larger than the original." },
    ergo: { name: "Ergo mix", bits: 626.1e9 * 8 / 1105230000000, share: 0.815, low: 0.80, high: 0.83, states: "by layer", on: "whole model, projected from the first shards",
      why: "Mostly 4-bit experts, with BF16 attention and FP32 embeddings. The projection is 500 to 520 GB from 626.1 GB." },
  };
  let sizing = false; // true while the person is typing a file size
  function clock(bytes) {
    const m = bytes * 8 / 1e8 / 60;
    return m < 1 ? "under a minute" : m < 90 ? Math.round(m) + " min" : m < 2880 ? (m / 60).toFixed(1) + " hours" : (m / 1440).toFixed(1) + " days";
  }
  function fileCompare(params) {
    const t = FILES[$("f-type").value] || FILES.bf16;
    const src = params * t.bits / 8, out = src * t.share, diff = src - out, smaller = diff >= 0;
    const pct = Math.abs(1 - t.share) * 100, by = pct.toFixed(0) + "% " + (smaller ? "smaller" : "larger");
    if (!sizing) $("f-size").value = src > 0 ? String(Number((src / 1e9).toPrecision(4))) : "";
    $("f-src").textContent = formatBytes(src);
    const quick = { src: formatBytes(src), out: formatBytes(out), by: by };
    document.querySelectorAll("[data-r]").forEach((d) => { d.textContent = quick[d.dataset.r]; });
    $("f-out").textContent = formatBytes(out);
    $("f-diff").textContent = formatBytes(Math.abs(diff)) + (smaller ? " smaller" : " larger");
    $("f-share").textContent = (t.share * 100).toFixed(1) + "%";
    $("f-bits").textContent = Number(t.bits.toFixed(2)) + " → " + (t.bits * t.share).toFixed(1);
    $("f-states").textContent = t.states;
    $("f-range").textContent = t.low === t.high ? "fixed" : formatBytes(src * t.low) + " to " + formatBytes(src * t.high);
    $("f-time").textContent = clock(src) + " → " + clock(out);
    $("f-why").textContent = t.why;
    if (!$("f-rows").firstChild) Object.keys(FILES).forEach((k) => {
      const f = FILES[k], tr = document.createElement("tr");
      [f.name, Number(f.bits.toFixed(2)), (f.bits * f.share).toFixed(1), f.low === f.high ? f.share.toFixed(2) : f.share.toFixed(2) + " (" + f.low.toFixed(2) + " to " + f.high.toFixed(2) + ")", f.on].forEach((c) => {
        const td = document.createElement("td"); td.textContent = c; tr.appendChild(td);
      });
      $("f-rows").appendChild(tr);
    });
    setView({ mode: "weight", op: weight.op || "weight", type: t.name, src: formatBytes(src), out: formatBytes(out), share: t.share, by: by, smaller: smaller,
      saved: formatBytes(Math.abs(diff)) + (smaller ? " saved" : " more"), bits: Number(t.bits.toFixed(2)) + " to " + (t.bits * t.share).toFixed(1) + " bits a weight, exact", levels: t === FILES.mx4 || t === FILES.ergo ? 16 : 64 });
    say("Weight file " + formatBytes(src) + ", Shell 64 file " + formatBytes(out) + ", " + by);
    return { src: src, out: out };
  }

  function angleBits(prec) {
    const values = 2 * 45 * Math.pow(10, prec) + 1;
    return Math.ceil(Math.log2(values));
  }

  function convert(params) {
    const prec = Number($("c-prec").value) || 1;
    const aBits = angleBits(prec);
    const sBits = 3 + 2 + 1 + aBits;
    const fp32 = params * 4;
    const shell = params * sBits / 8;
    const angleOnly = params * aBits / 8;
    const share = fp32 > 0 ? (shell / fp32) * 100 : 0;
    $("c-fp32").textContent = formatBytes(fp32);
    $("c-shell").textContent = formatBytes(shell);
    $("c-ratio").textContent = share.toFixed(2) + "%";
    $("c-collected").textContent = formatBytes(angleOnly);
    const rows = [
      ["Decimal index", "32", formatBytes(fp32), "—"],
      ["Shell 64 index", String(sBits), formatBytes(shell), aBits + " bits, " + formatBytes(angleOnly)],
    ];
    $("c-rows").replaceChildren();
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      row.forEach((cell) => {
        const td = document.createElement("td");
        td.textContent = cell;
        tr.appendChild(td);
      });
      $("c-rows").appendChild(tr);
    });
    return shell;
  }

  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      const [params, bits] = button.dataset.preset.split(":");
      $("w-params").value = params;
      $("w-qbits").value = bits;
      $("w-base").value = "FP32";
      $("w-group").value = "128";
      $("w-scale").value = "16";
      $("w-zp").value = bits === "4" ? "4" : "8";
      $("w-extra").value = "0";
      $("w-over").value = "0";
      weight.op = "preset";
      weight();
    });
  });
  ["w-params", "w-qbits", "w-base", "w-group", "w-scale", "w-zp", "w-extra", "w-over"].forEach((id) => {
    $(id).addEventListener("input", weight);
    $(id).addEventListener("change", weight);
  });
  $("f-type").addEventListener("change", () => { weight.op = "convert"; weight(); });
  $("f-size").addEventListener("input", () => {
    const t = FILES[$("f-type").value], gb = Number($("f-size").value);
    if (!(gb > 0)) return;
    sizing = true; $("w-params").value = String(Math.round(gb * 1e9 * 8 / t.bits)); weight(); sizing = false;
  });
  document.querySelectorAll("[data-file]").forEach((b) => b.addEventListener("click", () => {
    const [params, type] = b.dataset.file.split(":");
    $("w-params").value = params; $("f-type").value = type; weight.op = "preset"; weight();
  }));
  $("c-prec").addEventListener("change", () => { weight.op = "convert"; weight(); });
  weight();

  function fillEmotions() {
    const sel = $("r-emotion");
    Object.keys(R.EMOTIONS).sort().forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      sel.appendChild(opt);
    });
    sel.value = "neutral";
  }
  fillEmotions();

  function ctx() {
    const emotion = $("r-emotion").value;
    const shell = $("r-shell").value;
    if (emotion === "neutral" && !shell) return undefined;
    return { emotion: emotion, shell: shell || undefined };
  }

  function reflex() {
    const text = $("r-text").value.trim() || "1+1=";
    const result = R.analyze(text, R.empty(), ctx());
    const body = $("r-rows");
    body.replaceChildren();
    result.encoded.tokens.forEach((token) => {
      const decoded = R.decode(token.state);
      const tr = document.createElement("tr");
      [token.ch, token.state, decoded ? decoded.tool : "", decoded ? decoded.deg + "°" : "", decoded ? decoded.kind : ""].forEach((cell) => {
        const td = document.createElement("td");
        td.textContent = cell;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    $("r-field").textContent = result.encoded.field || "—";
    $("r-analysis").textContent = result.analysis.join("\n");
    $("r-response").textContent = result.response;
    setView({ mode: "reflex", op: "reflex", field: result.encoded.field || "—", answer: result.answer,
      tokens: result.encoded.tokens.map((t) => { const d = R.decode(t.state); return { ch: t.ch, state: t.state, tool: d ? d.tool : "", deg: d ? d.degrees : 0 }; }) });
    say(result.response);
    emit("reflex", "reflex", { tokens: result.encoded.tokens.length,
      emotion: $("r-emotion").value === "neutral" ? undefined : $("r-emotion").value, shell: $("r-shell").value || undefined });
  }

  function decodeState() {
    const raw = $("r-state").value.trim();
    const decoded = R.decode(raw);
    $("r-decode").textContent = decoded
      ? decoded.state + " = " + decoded.tool + (decoded.field ? " field" : "") + ", " + decoded.deg + "°, reads as " + (decoded.candidates.join(" or ") || "no seed character")
      : "Not a legal state. Tool m/p/e/h/s/k/r, kind d- / d+ / db / d, angle within ±45.0°.";
  }

  $("r-run").addEventListener("click", reflex);
  $("r-text").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); reflex(); }
  });
  $("r-decode-btn").addEventListener("click", decodeState);
  reflex();
  booted = true;

  document.querySelectorAll("[data-sheet]").forEach((b) => b.addEventListener("click", () => $(b.dataset.sheet).showModal()));
  document.querySelectorAll("dialog").forEach((d) => {
    d.querySelector("[data-close]").addEventListener("click", () => d.close());
    d.addEventListener("click", (e) => { if (e.target === d) d.close(); });
  });
  $("dock-toggle").addEventListener("click", () => {
    const open = document.body.classList.toggle("bare") === false;
    $("dock-toggle").setAttribute("aria-expanded", String(open));
    $("dock-toggle").textContent = open ? "Hide controls" : "Show controls";
  });
  setTimeout(() => document.documentElement.classList.add("ready"), 9000);
})();
