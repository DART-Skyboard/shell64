/* The live LEATR session, for the Shell 64 stage.
   Reads the same live table the Session Cube polls (config.json, then the active maze's latest-export.json) through the
   shared Apps Script bridge. When no session is being published it falls back to the Session Cube's own example session
   and says so. Also watches the Shell 64 activity feed, so other people's calculations reach the stage too.
   Every event is converted to a Shell 64 state by the encoder in ash-radian.js. Fires on window:
     s64:session  { source: 'live' | 'lastlive' | 'example', at, w, h, d, path: [{x,y,z,ev}], walls: [{x,y,z,n:[dx,dy,dz],k}] }
     s64:others   { n }   calculations made elsewhere since the last look */
(function () {
  "use strict";
  var SET = window.S64_FEED || {}; // a host page may set { gas, poll, base, quiet } first (see home/home-stage.js)
  var GAS = SET.gas || (window.LeatrBeacon && window.LeatrBeacon.GAS), POLL = SET.poll || 30000, R = window.AshRadian;
  var STEP = { left: [-1, 0, 0], right: [1, 0, 0], bottom: [0, -1, 0], top: [0, 1, 0], back: [0, 0, -1], front: [0, 0, 1] };
  var last = "", timer = 0, total = -1;

  function get(q) {
    return fetch(GAS + "?" + q + "&t=" + Date.now(), { cache: "no-store" }).then(function (r) { if (!r.ok) throw 0; return r.json(); });
  }
  function read(path) {
    return get("action=ashread&path=" + encodeURIComponent(path)).then(function (b) {
      return b && b.ok === true && "content" in b ? b.content : b;
    });
  }
  /* one analytics event -> one Shell 64 index entry: tool (3 bits), kind (2), sign (1), angle */
  function convert(e) {
    var label = String(e.label || "").replace(/_/g, " "), enc = R.encode(label || "0"), s = enc.field || (enc.tokens[0] && enc.tokens[0].state) || "md0.0";
    var d = R.decode(s) || { tool: "Maze", degrees: 0 };
    return { label: label, detail: e.detail == null ? "" : String(e.detail), cat: String(e.category || ""), state: s, tool: d.tool, deg: d.degrees };
  }
  function model(raw, source) {
    var c = raw.cube, w = c.width, h = c.height, dp = c.depth, on = {}, walls = [];
    var layer = (raw.pathIndex && raw.pathIndex[0] && raw.pathIndex[0].path) || [];
    var path = layer.slice().sort(function (a, b) { return a.order - b.order; }).map(function (n) {
      on[n.x + "," + n.y + "," + n.z] = 1;
      return { x: n.x, y: n.y, z: n.z, ev: (n.events || []).map(convert) };
    });
    if (path.length < 2) return null;
    c.cells.forEach(function (q) {
      if (q.walls) Object.keys(STEP).forEach(function (f) {
        if (!q.walls[f]) return;
        var s = STEP[f], low = s[0] + s[1] + s[2] < 0, edge = f === "left" ? !q.x : f === "back" ? !q.z : f === "bottom" ? !q.y : f === "right" ? q.x === w - 1 : f === "top" ? q.y === h - 1 : q.z === dp - 1;
        if (low && !edge) return;
        var near = on[q.x + "," + q.y + "," + q.z] || on[(q.x + s[0]) + "," + (q.y + s[1]) + "," + (q.z + s[2])];
        walls.push({ x: q.x, y: q.y, z: q.z, n: s, k: near ? 0 : edge ? 1 : 2 });
      });
    });
    return { source: source, at: raw.exportedAt || "", w: w, h: h, d: dp, path: path, walls: walls };
  }
  function send(raw, source) {
    var m = raw && raw.cube && raw.cube.cells ? model(raw, source) : null;
    if (!m) return false;
    var key = source + m.at + m.path.length;
    if (key !== last) { last = key; window.S64Session = m; window.dispatchEvent(new CustomEvent("s64:session", { detail: m })); }
    return true;
  }
  /* No live answer: show the most recent real live session (stage/last-live.json, copied from the LEATR live folder),
     and only if that's missing, the Session Cube's example. */
  function example() {
    if (last.indexOf("lastlive") === 0 || last.indexOf("example") === 0) return;
    var base = SET.base || "";
    fetch(base + "stage/last-live.json?d=" + new Date().toISOString().slice(0, 10)).then(function (r) { if (!r.ok) throw 0; return r.json(); })
      .then(function (r) { if (!send(r, "lastlive")) throw 0; })
      .catch(function () { fetch(base + "stage/example-session.json").then(function (r) { return r.json(); }).then(function (r) { send(r, "example"); }).catch(function () {}); });
  }
  /* the words the stages print for where the session came from */
  window.S64Source = function (m) {
    if (!m) return "";
    if (m.source === "live") return "Live session";
    if (m.source === "lastlive") { var d = new Date(m.at); return isNaN(d) ? "Last live session" : "Live session, " + d.toLocaleDateString("en-US", { month: "short", day: "numeric" }); }
    return "Example session";
  };
  function poll() {
    clearTimeout(timer); timer = setTimeout(poll, POLL + Math.random() * 3000);
    if (document.hidden) return;
    read("ashtree/analytics-live/config.json").then(function (c) {
      if (!c || !c.enabled || !c.mazeId) return example();
      return read("ashtree/analytics-live/" + c.mazeId + "/latest-export.json").then(function (r) { if (!send(r, "live")) example(); });
    }).catch(example);
    if (!SET.quiet) get("action=shell64activity").then(function (a) {
      var n = a && a.v === 1 ? Number(a.total) || 0 : -1;
      if (n >= 0) { if (total >= 0 && n > total) window.dispatchEvent(new CustomEvent("s64:others", { detail: { n: n - total } })); total = n; }
    }).catch(function () {});
  }
  document.addEventListener("visibilitychange", function () { if (!document.hidden) poll(); });
  example(); poll();
})();
