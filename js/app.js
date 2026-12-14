(function () {
  const $ = (id) => document.getElementById(id);
  const R = window.AshRadian;

  function show(mode) {
    $("weight").hidden = mode !== "weight";
    $("reflex").hidden = mode !== "reflex";
    $("mode-weight").classList.toggle("active", mode === "weight");
    $("mode-reflex").classList.toggle("active", mode === "reflex");
  }
  $("mode-weight").addEventListener("click", () => show("weight"));
  $("mode-reflex").addEventListener("click", () => show("reflex"));

  // LEATR activity: every user calculation is announced as a `shell64:calc` window event
  // (numbers and op names only, never prompt text). js/leatr-beacon.js relays it to Autumn.
  let booted = false;
  function emit(op, mode, stats) {
    if (!booted) return; // the page's own first render is not a user calculation
    try { window.dispatchEvent(new CustomEvent("shell64:calc", { detail: { op: op, mode: mode, stats: stats || {}, ts: Date.now() } })); } catch (e) {}
  }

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
    emit(weight.op || "weight", "weight", { params: params, qbits: qBits, baseBits: baseBits, group: group,
      quantBytes: Math.round(total / 8), denseBytes: Math.round(dense / 8), ratio: Number(ratio.toFixed(4)),
      precision: Number($("c-prec").value) || 1, shellBytes: shellBytes });
    weight.op = null;
  }

  function legalStates(prec) {
    const steps = 45 * Math.pow(10, prec) + 1;
    const kinds = steps + steps + (2 * steps - 1) + 1;
    return 7 * 2 * kinds;
  }

  function convert(params) {
    const prec = Number($("c-prec").value) || 1;
    const states = legalStates(prec);
    const record = 107 + Math.max(0, prec - 1);
    const collected = params * record;
    const condensed = states * record;
    const fp32 = params * 4;
    $("c-fp32").textContent = formatBytes(fp32);
    $("c-collected").textContent = formatBytes(collected);
    $("c-shell").textContent = formatBytes(condensed);
    const ratio = condensed > 0 ? fp32 / condensed : 0;
    $("c-ratio").textContent = ratio >= 1000 ? Math.round(ratio).toLocaleString() + "×" : ratio.toFixed(2) + "×";
    const rows = [
      ["Decimal index", params.toLocaleString() + " coefficients × 4 bytes. A traditional weight file.", formatBytes(fp32)],
      ["Shell 64, as collected", params.toLocaleString() + " data points × " + record + " bytes. Tool, kind, and angle. No decimal is stored.", formatBytes(collected)],
      ["63 checks, math, physics", "These refine the angle already on the point. They do not add another index.", "—"],
      ["Shell 64, after refinement", states.toLocaleString() + " legal states × " + record + " bytes. A matching context raises n. This is the floor at this precision.", formatBytes(condensed)],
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
    $("c-note").textContent =
      params.toLocaleString() + " collected data points are not written as decimals. As collected, the Shell 64 index is " +
      formatBytes(collected) + " — one state record each, larger than the " + formatBytes(fp32) +
      " decimal index, because the syntax is on the point. Refinement merges points that resolve to the same state: the angle is the mean of their context, and a repeat only raises n. At " +
      prec + " decimal place" + (prec > 1 ? "s" : "") + " that index cannot be smaller than " + formatBytes(condensed) +
      " (" + states.toLocaleString() + " legal states). It reaches that floor only when every point has collapsed onto those states and the original text is not kept on the row. A context that does not merge stays its own row, so a real index sits between the collected size and that floor. The floor is not the scraped data read back out.";
    return condensed;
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
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) reflex();
  });
  $("r-decode-btn").addEventListener("click", decodeState);
  reflex();
  booted = true;
})();
