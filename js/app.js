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
    const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let value = bytes;
    let i = 0;
    while (value >= 1024 && i < units.length - 1) {
      value /= 1024;
      i += 1;
    }
    const digits = value >= 100 ? 2 : value >= 10 ? 3 : 4;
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
    const shellBytes = convert(params);
    setView({ mode: "weight", op: weight.op || "weight", bits: qBits, quant: formatBytes(total / 8), dense: formatBytes(dense / 8), base: $("w-base").value,
      ratio: ratio >= 1000 ? Math.round(ratio) + "×" : ratio.toFixed(2) + "×", saved: saved.toFixed(1) + "%", share: dense > 0 ? total / dense : 0,
      shell: $("c-shell").textContent, shellShare: dense > 0 ? shellBytes * 8 / dense : 0 });
    say($("s-quant").textContent + ", " + $("s-ratio").textContent + " smaller");
    emit(weight.op || "weight", "weight", { params: params, qbits: qBits, baseBits: baseBits, group: group,
      quantBytes: Math.round(total / 8), denseBytes: Math.round(dense / 8), ratio: Number(ratio.toFixed(4)),
      precision: Number($("c-prec").value) || 1, shellBytes: shellBytes });
    weight.op = null;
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
