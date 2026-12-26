/* Live particle panels for the background video on dartmeadow.com.
     <script src="https://shell64.dartmeadow.com/home/home-stage.js" defer></script>
   The page's own video (#bgvid) is left alone. This lays a see-through canvas over it and draws one floating panel per scene, fed by
   the live LEATR session, tracked to the footage and cut out behind her:
     1  the code glass on the mountain     the session as a double helix, one strand per side of the walk
     2  the ring display                   the session as a clock of bars standing out of the ring
     3  the Shell 64 room                  Ergo's weight file against its Shell 64 file, with the session cube; it follows her turn
   home/track.bin   one pose a frame: 3x4 matrix, half width, half height, focal length (960 px wide picture), scene
   home/matte.bin   her outline, 640x360 in 16 levels, frames XORed and deflated in runs (home/matte.json)
   Both hold frames 1-897. After that this video runs backwards: frame f shows frame 1794 - f. They fit static/shell64.mp4 only.
   The newer cut, static/home-bg.mp4, has its writing wiped off the glass, so its panels stand on the real glass in the picture:
   home/track2.bin, matte2.bin and matte2.json (which also lists the scenes and which stored frame each video frame uses). */
(function () {
  "use strict";
  if (window.__homeStage) return; window.__homeStage = function () { return null; };
  var me = document.currentScript, BASE = new URL("../", me && me.src || location.href).href;
  var FPS = 30, HALF = 897, TOTAL = 1340, IDX = null, V2 = false, vid = document.getElementById("bgvid");
  if (!vid || matchMedia("(prefers-reduced-motion: reduce)").matches || (navigator.connection && navigator.connection.saveData) || typeof DecompressionStream !== "function") return;
  var cv = document.createElement("canvas"); cv.setAttribute("aria-hidden", "true");
  cv.style.cssText = "position:fixed;left:0;top:0;width:100%;height:100%;z-index:-9;pointer-events:none;margin:0;max-width:none";
  var gl = cv.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false }); if (!gl) return;
  V2 = /home-bg/.test((vid.querySelector("source") || vid).src || "");
  /* when each scene's panel is there, in video frames: in from-to, out from-to */
  var SC = { 1: [32, 50, 292, 306], 2: [336, 350, 434, 445], 3: [464, 484, 1314, 1328] };

  var HEAD = `#version 300 es
precision highp float;
uniform mat4x3 uM;uniform vec4 uCam,uView;uniform float uS;
vec4 project(vec3 p){vec3 q=uM*vec4(p*uS,1.);q.xy+=uCam.zw*q.z;vec2 px=vec2(480.,270.)*q.z+uCam.x*q.xy;return vec4((px*uView.xy+uView.zw*q.z)*vec2(1.,-1.),0.,q.z);}`;
  var VS = HEAD + `
layout(location=0) in vec3 aA;layout(location=1) in vec4 aCA;layout(location=2) in vec3 aB;layout(location=3) in vec4 aCB;layout(location=4) in vec3 aM;
uniform float uT,uPx,uWalk,uKeep,uBurst,uFig;uniform int uN;uniform mat3 uSpin;uniform vec3 uAt,uLag;uniform vec4 uPtr;
out vec4 vC;
float h1(float n){return fract(sin(n*12.9898)*43758.5453);}
vec3 swirl(vec3 p,float t){return vec3(sin(p.y*3.1+t*1.3)+cos(p.z*2.3-t),sin(p.z*2.7+t*1.1)+cos(p.x*2.9+t*.7),sin(p.x*3.3-t*.9)+cos(p.y*2.1+t*1.2));}
void main(){
  float id=float(gl_VertexID),r=h1(id*.317+.7),r2=h1(id*.733+.2);
  if(r2>uKeep&&gl_VertexID<uN){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=0.;return;}
  float m=clamp((uT-aM.y-r*.35)/.8,0.,1.);m=m*m*(3.-2.*m);float fly=sin(m*3.14159),glow=1.,size=.75+.6*r;
  vec3 p=mix(aA,aB,m);vec4 col=mix(aCA,aCB,m);
  if(gl_VertexID<uN){
    p+=swirl(p*2.,uT)*.07*fly;p*=1.+uBurst*(.3+r);
    if(aM.x>=0.){float d=uWalk-aM.x;glow=.62+2.4*exp(-max(d,0.)*.2)*step(-.2,d)+.3*step(0.,d);if(aM.z>.5){size*=1.35;glow*=1.1+.35*sin(uT*2.6+aM.x);}if(abs(d)<.8)size*=1.6;}
    p=uSpin*(p*uFig)+uAt;
  }else{p+=swirl(p*1.7+r,uT*.8)*.09*fly;p+=vec3(sin(uT*1.1+r*50.),cos(uT*1.3+r2*50.),sin(uT*.9+r*80.)*3.)*.0012;glow=.9+.25*sin(uT*1.7+p.x*3.+r*6.);}
  p+=uLag*max(0.,r-.76)*3.2;                                             /* loose ones trail when the panel moves */
  vec2 dp=p.xy-uPtr.xy;float pd=length(dp)+1e-4,pu=uPtr.z*exp(-pd*pd*14.);p.xy+=dp/pd*pu*.2;p.z-=pu*.3*r;glow+=pu*.6;
  gl_Position=project(p);
  float px=uPx*(gl_VertexID<uN?size/sqrt(uKeep):size*.92)*uS*uCam.x/gl_Position.w*.0062,sz=max(px,1.25);
  gl_PointSize=min(sz,uPx*8.);vC=vec4(col.rgb*glow,col.a*min(1.,px*px/(sz*sz)));
}`;
  var FS = `#version 300 es
precision mediump float;in vec4 vC;uniform float uSolid;out vec4 o;
void main(){float a=vC.a*smoothstep(.5,.12,length(gl_PointCoord-.5));o=vec4(vC.rgb*a,a*uSolid);}`;
  /* the sheet of dark glass the words stand on */
  var GVS = HEAD + `layout(location=0) in vec2 aP;uniform vec4 uRect;out vec2 vU;void main(){vU=mix(uRect.xy,uRect.zw,aP*1.16-.08);gl_Position=project(vec3(vU,.03));}`;
  var GFS = `#version 300 es
precision highp float;in vec2 vU;uniform vec4 uRect;uniform float uT,uTint;out vec4 o;
void main(){vec2 c=(uRect.xy+uRect.zw)*.5,h=(uRect.zw-uRect.xy)*.5,q=abs(vU-c)-h+.09;float d=length(max(q,0.))+min(max(q.x,q.y),0.)-.09;
  float aa=fwidth(d),in_=smoothstep(aa,-aa,d),line=smoothstep(.014,.0,abs(d)),halo=exp(-abs(d)*26.)*.34;
  float dim=smoothstep(.1,.32,uTint)*.6+.4;float run=.55+.45*sin(atan(vU.y-c.y,vU.x-c.x)*2.-uT*.9),sheen=smoothstep(.5,0.,abs((vU.x-c.x)*.8+(vU.y-c.y)+1.6*sin(uT*.23)))*.05;
  vec3 e=mix(vec3(.24,.55,1.),vec3(.7,.92,1.),run);float a=in_*uTint;
  o=vec4(vec3(.02,.06,.12)*a+e*dim*(line*(.3+.4*run)+halo*(.22+.34*run))+vec3(.4,.7,1.)*sheen*in_,a+line*.25*dim);}`;
  var CVS = `#version 300 es
precision highp float;out vec2 vS;void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1)*2.;vS=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
  var CFS = `#version 300 es
precision highp float;in vec2 vS;uniform sampler2D uP,uMat;uniform vec4 uView;uniform float uShow,uCut,uSolid;out vec4 o;
void main(){vec2 px=((vec2(vS.x,1.-vS.y)*2.-1.)-uView.zw)/uView.xy;float m=smoothstep(.12,.88,texture(uMat,px/vec2(960.,540.)).r)*uCut;
  vec4 p=textureLod(uP,vS,0.);vec3 b=textureLod(uP,vS,2.4).rgb*.42+textureLod(uP,vS,4.2).rgb*.42,w=textureLod(uP,vS,4.8).rgb;
  float k=1.-m;vec3 c=(p.rgb+b*(1.-.6*uSolid))*k+w*m*k*2.4;c=mix(c,1.-exp(-c*1.2),smoothstep(.7,1.5,max(c.r,max(c.g,c.b))));
  o=vec4(c,clamp(p.a,0.,1.)*k)*uShow;}`;
  function prog(v, f) {
    var p = gl.createProgram(), u = {};
    [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(function (x) { var s = gl.createShader(x[0]); gl.shaderSource(s, x[1]); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); });
    gl.linkProgram(p); for (var i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { var a = gl.getActiveUniform(p, i).name; u[a] = gl.getUniformLocation(p, a); } u.p = p; return u;
  }
  var PP, GP, CP; try { PP = prog(VS, FS); GP = prog(GVS, GFS); CP = prog(CVS, CFS); } catch (e) { console.warn("home stage", e); return; }

  /* ---------- particles ---------- */
  var small = Math.min(innerWidth, innerHeight) < 600, NF = small ? 20000 : 30000, NT = small ? 16000 : 28000, NK = small ? 5000 : 8000, N = NF + NT + NK, T = 0, rnd = Math.random;
  var A = new ArrayBuffer(N * 16), B = new ArrayBuffer(N * 16), Af = new Float32Array(A), Bf = new Float32Array(B), Au = new Uint8Array(A), Bu = new Uint8Array(B), Mt = new Float32Array(N * 3);
  var va = gl.createVertexArray(), bA = gl.createBuffer(), bB = gl.createBuffer(), bM = gl.createBuffer(); gl.bindVertexArray(va);
  [[bA, A, 0], [bB, B, 2]].forEach(function (x) { gl.bindBuffer(gl.ARRAY_BUFFER, x[0]); gl.bufferData(gl.ARRAY_BUFFER, x[1], gl.DYNAMIC_DRAW); gl.vertexAttribPointer(x[2], 3, gl.FLOAT, false, 16, 0); gl.vertexAttribPointer(x[2] + 1, 4, gl.UNSIGNED_BYTE, true, 16, 12); gl.enableVertexAttribArray(x[2]); gl.enableVertexAttribArray(x[2] + 1); });
  gl.bindBuffer(gl.ARRAY_BUFFER, bM); gl.bufferData(gl.ARRAY_BUFFER, Mt, gl.DYNAMIC_DRAW); gl.vertexAttribPointer(4, 3, gl.FLOAT, false, 12, 0); gl.enableVertexAttribArray(4);
  var qv = gl.createVertexArray(); gl.bindVertexArray(qv); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.enableVertexAttribArray(0);
  var ev = gl.createVertexArray(); gl.bindVertexArray(null);
  function retarget(from, n, put) {
    Af.set(Bf.subarray(from * 4, (from + n) * 4), from * 4); var o = { x: 0, y: 0, z: 0, c: [0, 0, 0], a: 0, s: -1, e: 0 };
    for (var i = 0; i < n; i++) { var k = from + i, j = k * 4, b = k * 16 + 12; o.s = -1; o.e = 0; put(i, n, o); Bf[j] = o.x; Bf[j + 1] = o.y; Bf[j + 2] = o.z; Bu[b] = o.c[0]; Bu[b + 1] = o.c[1]; Bu[b + 2] = o.c[2]; Bu[b + 3] = Math.max(0, Math.min(255, o.a * 255)); Mt[k * 3] = o.s; Mt[k * 3 + 1] = T; Mt[k * 3 + 2] = o.e; }
    gl.bindBuffer(gl.ARRAY_BUFFER, bA); gl.bufferSubData(gl.ARRAY_BUFFER, from * 16, Au, from * 16, n * 16); gl.bindBuffer(gl.ARRAY_BUFFER, bB); gl.bufferSubData(gl.ARRAY_BUFFER, from * 16, Bu, from * 16, n * 16); gl.bindBuffer(gl.ARRAY_BUFFER, bM); gl.bufferSubData(gl.ARRAY_BUFFER, from * 12, Mt, from * 3, n * 3);
  }
  var ICE = [112, 196, 255], BLUE = [64, 124, 240], GOLD = [240, 188, 112], TEAL = [120, 236, 218], CORAL = [255, 128, 102], PALE = [240, 244, 255], DIM = [178, 212, 250];
  var CAT = { stage: TEAL, tool: GOLD, emotion: CORAL, jots_game: [244, 212, 144], realtime_feed: [160, 220, 255], presence: [198, 170, 255], shell64: GOLD };

  /* 1: the walk wound into a double helix. One strand is the walk, the other its mirror; every event is a rung in its own colour. */
  function helix(m) {
    var L = m.path.length, ev = []; m.path.forEach(function (n, i) { if (n.ev.length) ev.push(i); });
    var W = 2.6 * 6.2832, H = 1.12, R = .4, at = function (f, o) { var t = f / (L - 1), a = t * W + o; return [Math.cos(a) * R, (t - .5) * H, Math.sin(a) * R]; }, nS = Math.round(NF * .66), nR = ev.length ? Math.round(NF * .2) : 0;
    retarget(0, NF, function (i, n, o) {
      if (i < nS) { var f = rnd() * (L - 1), q = at(f, i & 1 ? 3.1416 : 0), w = .028 * Math.sqrt(rnd()), a = rnd() * 6.283; o.x = q[0] + Math.cos(a) * w; o.y = q[1] + Math.sin(a) * w; o.z = q[2] + (rnd() - .5) * .05; o.c = i & 1 ? BLUE : ICE; o.a = .62; o.s = f; }
      else if (i < nS + nR) { var s = ev[(i - nS) % ev.length], e = m.path[s].ev[0], u = at(s, 0), v = at(s, 3.1416), k = rnd(), end = rnd() < .45, j = .034 * (end ? 1 : .22); if (end) k = rnd() < .5 ? 0 : 1; o.x = u[0] + (v[0] - u[0]) * k + (rnd() - .5) * j * 2; o.y = u[1] + (rnd() - .5) * j * 2; o.z = u[2] + (v[2] - u[2]) * k + (rnd() - .5) * j * 2; o.c = CAT[e.cat] || PALE; o.a = .72; o.s = s; o.e = 1; }
      else { var b = rnd() * 6.283, c = .62 + .16 * rnd(); o.x = Math.cos(b) * c; o.y = (rnd() - .5) * H * 1.15; o.z = Math.sin(b) * c; o.c = ICE; o.a = .16; }
    });
  }
  /* 2: a clock of the session around her ring: how much happened in each part of the walk, standing out towards you */
  function clock(m) {
    var K = 72, bin = [], top = 1, L = m.path.length, i; for (i = 0; i < K; i++) bin.push({ n: 0, c: BLUE });
    m.path.forEach(function (p, k) { var b = bin[Math.min(K - 1, k / L * K | 0)]; p.ev.forEach(function (e) { b.n++; b.c = CAT[e.cat] || PALE; }); }); bin.forEach(function (b) { top = Math.max(top, b.n); });
    var w = bin.map(function (b) { return .35 + Math.sqrt(b.n / top) * 1.6; }), sum = 0, cum = w.map(function (x) { return sum += x; });
    retarget(0, NF, function (i, n, o) {
      if (i < n * .2) { var a0 = rnd() * 6.2832, r0 = i % 3 ? .655 + (rnd() - .5) * .012 : .99 + (rnd() - .5) * .01; o.x = Math.sin(a0) * r0; o.y = -Math.cos(a0) * r0; o.z = -.02 - (i % 3 ? 0 : .1) + (rnd() - .5) * .03; o.c = ICE; o.a = .62; o.s = a0 / 6.2832 * (L - 1); return; }
      var x = rnd() * sum, k = 0; while (cum[k] < x) k++; var b = bin[k], v = Math.sqrt(b.n / top), a = (k + .16 + rnd() * .68) / K * 6.2832, len = .035 + v * .235, r = .69 + rnd() * len, dz = .05 + v * .34, z = rnd(), f = rnd();
      if (f < .4) r = .69 + (rnd() < .3 ? 0 : len); else if (f < .8) z = 1; o.x = Math.sin(a) * r; o.y = -Math.cos(a) * r; o.z = -z * dz; o.c = b.n ? b.c : BLUE; o.a = b.n ? .7 : .4; o.s = (k + .5) / K * (L - 1); o.e = b.n ? 1 : 0;
    });
  }
  /* 3: the session cube, small, standing out of the panel */
  function cube(m) {
    var P = m.path, L = P.length, ev = [], S = Math.max(m.w, m.h, m.d), c = [(m.w - 1) / 2, (m.h - 1) / 2, (m.d - 1) / 2]; P.forEach(function (n, i) { if (n.ev.length) ev.push(i); });
    var nT = Math.round(NF * .5), nE = ev.length ? Math.round(NF * .26) : 0;
    retarget(0, NF, function (i, n, o) {
      if (i < nT) { var f = rnd() * (L - 1), k = Math.min(L - 2, f | 0), t = f - k, p = P[k], q = P[k + 1], j = .15; if (Math.abs(p.x - q.x) + Math.abs(p.y - q.y) + Math.abs(p.z - q.z) > 1) t = Math.round(t); o.x = p.x + (q.x - p.x) * t + (rnd() - .5) * j; o.y = p.y + (q.y - p.y) * t + (rnd() - .5) * j; o.z = p.z + (q.z - p.z) * t + (rnd() - .5) * j; o.c = ICE; o.a = .5; o.s = f; }
      else if (i < nT + nE) { var s = ev[(i - nT) % ev.length], e = P[s].ev[0], a = rnd() * 6.283, z = rnd() * 2 - 1, g = Math.sqrt(1 - z * z), R = .3; o.x = P[s].x + g * Math.cos(a) * R; o.y = P[s].y + z * R; o.z = P[s].z + g * Math.sin(a) * R; o.c = CAT[e.cat] || PALE; o.a = .6; o.s = s; o.e = 1; }
      else { var ax = rnd() * 3 | 0, w = [0, 0, 0].map(function () { return rnd() < .5 ? -.5 : S - .5; }); w[ax] = rnd() * S - .5; o.x = w[0] - (S - 1) / 2 + c[0]; o.y = w[1] - (S - 1) / 2 + c[1]; o.z = w[2] - (S - 1) / 2 + c[2]; o.c = ICE; o.a = .5; }
      o.x = (o.x - c[0]) / S; o.y = -(o.y - c[1]) / S; o.z = (o.z - c[2]) / S;
    });
  }

  /* 3, newer cut: two towers on the blank glass, as tall as the two files, and the session streaming from one into the other */
  function towers(m) {
    var L = m.path.length, S = ERGO.share, ta = [-.62, 1.06, ICE], tb = [.46, 1.06 * S, GOLD], base = .6, w = .2, nT = Math.round(NF * .66), slab = 26;
    retarget(0, NF, function (i, n, o) {
      if (i < nT) {
        var t = i % 1000 < 550 ? ta : tb, h = t[1] / 1.06 * slab, k = rnd() * h | 0, y = (k + rnd() * .5) / slab * 1.06, f = rnd() * 4 | 0, a = rnd() * 2 - 1, edge = rnd() < .42; if (edge) a = a < 0 ? -1 : 1;
        var x = f === 0 ? -1 : f === 1 ? 1 : a, z = f === 2 ? -1 : f === 3 ? 1 : f < 2 ? a : a; if (rnd() < .1) { x = rnd() * 2 - 1; z = rnd() * 2 - 1; y = t[1]; }
        o.x = t[0] + x * w; o.y = base - Math.min(y, t[1]); o.z = z * w; o.c = t[2]; o.a = edge ? .62 : .4; o.s = y / 1.06 * L * .45 + (t === tb ? L * .5 : 0);
      } else {
        var g = rnd(), s = Math.min(L - 1, g * L | 0), e = m.path[s].ev[0], r = .12 * (1 - g) + .03, q = rnd() * 6.283, d = Math.sqrt(rnd()), arc = Math.sin(g * 3.1416);
        o.x = ta[0] + (tb[0] - ta[0]) * g + Math.cos(q) * r * d * .5; o.y = base - ta[1] * (1 - g) - tb[1] * g - arc * .16 + Math.sin(q) * r * d; o.z = Math.cos(q * 1.7) * r * d - arc * .3; o.c = e ? CAT[e.cat] || PALE : ICE; o.a = e ? .7 : .28; o.s = g * L; o.e = e ? 1 : 0;
      }
    });
    words(NF, NT, [{ t: ERGO.src + " GB", x: -.98, y: -.74, h: .235, w: 650, max: .9 }, { t: ERGO.out + " GB", x: .1, y: -.46, h: .235, c: [255, 210, 138], w: 650, max: .9 },
      { t: "Amazon Ergo", x: -.92, y: .8, h: .125, c: DIM, w: 600, max: .8 }, { t: "In Shell 64", x: .2, y: .8, h: .125, c: GOLD, w: 600, max: .8 }, { t: Math.round((1 - S) * 100) + "% smaller, projected", x: -.92, y: .99, h: .125, c: TEAL, w: 600, max: 1.9 }]);
    words(NF + NT, NK, []);
  }

  /* ---------- words ---------- */
  var tc = document.createElement("canvas"), tx = tc.getContext("2d", { willReadFrequently: true }), FONT = '"S64 Sans",system-ui,sans-serif', SCL = 230;
  function words(from, cnt, items) {
    var list = [], sum = 0;
    items.forEach(function (it) {
      if (it.rect) { var a = it.rect[2] * it.rect[3] * SCL * SCL * (it.d || .5); list.push({ it: it, n: a }); sum += a; return; }
      var px = it.h * SCL; tx.font = (it.w || 600) + " " + px + "px " + FONT; var w = tx.measureText(it.t).width, k = it.max && w > it.max * SCL ? it.max * SCL / w : 1; px *= k;
      tc.width = Math.min(1600, Math.ceil(w * k) + 6); tc.height = Math.ceil(px * 1.4); tx.font = (it.w || 600) + " " + px + "px " + FONT; tx.fillStyle = "#fff"; tx.fillText(it.t, 2, px);
      var d = tx.getImageData(0, 0, tc.width, tc.height).data, pts = []; for (var i = 0, n = tc.width * tc.height; i < n; i++) if (d[i * 4 + 3] > 110) pts.push(i % tc.width, i / tc.width | 0);
      if (pts.length) { list.push({ it: it, pts: pts, b: px, n: pts.length / 2 * (it.d || 1) }); sum += pts.length / 2 * (it.d || 1); }
    });
    var at = 0, over = Math.max(1, cnt / (sum || 1)), pi = 0; list.forEach(function (l) { l.from = at; at += Math.floor(l.n / (sum || 1) * cnt); l.to = at; });
    retarget(from, cnt, function (i, n, o) {
      while (pi < list.length - 1 && i >= list[pi].to) pi++; var l = list[pi]; if (!l || i >= l.to) { o.a = 0; o.x = rnd() * 2 - 1; o.y = rnd() * 2 - 1; o.z = -.3; return; }
      var it = l.it; if (it.rect) { var r = it.rect, bx = rnd(), by = rnd(); if (it.hollow) { if (rnd() < .3) bx = bx < .5 ? 0 : 1; else by = by < .5 ? 0 : 1; } o.x = r[0] + bx * r[2]; o.y = r[1] + by * r[3]; o.z = -.05 - rnd() * .09; }
      else { var q = (i * 7919 % (l.pts.length / 2)) * 2; o.x = it.x + (l.pts[q] - 2 + rnd()) / SCL; o.y = it.y + (l.pts[q + 1] - l.b + rnd()) / SCL; o.z = -.05 - rnd() * .03; }
      o.c = it.c || PALE; o.a = (it.a || .85) * Math.min(1, 1.3 / Math.sqrt(over));
    });
  }
  /* Ergo, whole model: 626.1 GB as published, 500-520 GB projected in Shell 64 (tools/transmute/SPEC.md section 12; same figures as js/app.js) */
  var ERGO = { src: 626.1, out: 510.3, share: .815 };
  function ergo() {
    var x = -1.1, w = 1.5, s = ERGO.share;
    words(NF, NT, [{ t: "Amazon Ergo weights", x: x, y: -.68, h: .155, c: DIM, w: 600, max: w }, { t: ERGO.src + " GB", x: x, y: -.345, h: .34, w: 650, max: w }, { rect: [x, -.27, w, .085], c: ICE, a: .75, d: .35 },
      { t: "In Shell 64", x: x, y: .02, h: .155, c: GOLD, w: 600 }, { t: ERGO.out + " GB", x: x, y: .375, h: .38, c: [255, 210, 138], w: 650, max: w }, { rect: [x, .45, w, .085], c: BLUE, a: .5, hollow: 1, d: .25 }, { rect: [x, .45, w * s, .085], c: GOLD, a: .85, d: .4 },
      { t: Math.round((1 - s) * 100) + "% smaller, projected", x: x, y: .77, h: .175, c: TEAL, w: 650, max: 2.05 }]);
    words(NF + NT, NK, []);
  }
  function brief(t) { if (t.length > 20) { t = t.slice(0, 21); t = t.slice(0, Math.max(8, t.lastIndexOf(" "))).replace(/ (and|or|of|the)$/, ""); } return t.charAt(0).toUpperCase() + t.slice(1); }
  function ticker(i) {
    if (scene === 3) return; var e = sess.path[i].ev[0], z = scene === 2 ? fit[2] : 1, y = scene === 1 ? (V2 ? .64 : .7) : 1.07 + .36 * z - .16, x = scene === 1 ? (V2 ? -1.1 : -.93) : -.98 * z, h = (V2 && scene === 1 ? .15 : .135) * z, sw = (tx.font = "600 100px " + FONT, tx.measureText(e.state).width / 100 * h) + .08;
    words(NF + NT, NK, [{ t: e.state, x: x, y: y + .16, h: h, c: GOLD, w: 600 }, { t: brief(e.label), x: x + sw, y: y + .16, h: h, c: CAT[e.cat] || PALE, w: 650, max: 1.86 * z - sw }]);
  }
  function dress() { /* put on the display for this scene */
    if (!sess || !scene) return; var live = window.S64Source ? S64Source(sess) : sess.source === "live" ? "Live session" : "Example session", n = 0; sess.path.forEach(function (p) { n += p.ev.length; });
    walk = 0; ticked = -1; tickAt = 0;
    if (scene === 1 && V2) { helix(sess); words(NF, NT, [{ t: live, x: -1.1, y: -.64, h: .17, c: PALE, w: 650 }, { t: n + " events in " + sess.path.length + " steps", x: -1.1, y: .62, h: .12, c: DIM, w: 550 }]); }
    else if (scene === 1) { helix(sess); words(NF, NT, [{ t: live, x: -.93, y: -.76, h: .16, c: PALE, w: 650 }, { t: n + " events in " + sess.path.length + " steps", x: -.93, y: .68, h: .105, c: DIM, w: 550 }]); }
    else if (scene === 2) { clock(sess); var z = fit[2]; words(NF, NT, [{ t: live, x: -.98 * z, y: 1.07 + .19 * z, h: .125 * z, c: PALE, w: 650 }, { t: n + " events", x: .42 * z, y: 1.07 + .19 * z, h: .125 * z, c: DIM, w: 550 }]); }
    else if (V2) towers(sess); else { cube(sess); ergo(); }
  }

  /* ---------- her outline ---------- */
  var mat = null, blob = null, runs = {}, busy = {}, MW = 640, MH = 360, cur = null, curKey = -1, outP = new Uint8Array(MW * MH), hi = new Uint8Array(256), lo = new Uint8Array(256), shown = -1;
  for (var q0 = 0; q0 < 256; q0++) { hi[q0] = (q0 >> 4) * 17; lo[q0] = (q0 & 15) * 17; }
  function want(k) {
    if (runs[k] || busy[k] || k < 0 || k >= mat.at.length - 1) return; busy[k] = 1;
    new Response(new Blob([blob.subarray(mat.at[k], mat.at[k + 1])]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer().then(function (b) {
      delete busy[k]; runs[k] = new Uint8Array(b); var ks = Object.keys(runs); if (ks.length > 3) { ks.sort(function (a, c) { return Math.abs(c - k) - Math.abs(a - k); }); delete runs[ks[0]]; }
    }).catch(function () { delete busy[k]; });
  }
  function matte(f) { /* f: 1..HALF. true once the outline for this very frame is in the texture */
    if (shown === f) return true; var k = (f - 1) / mat.run | 0, i = (f - 1) % mat.run, S = MW * MH / 2, r = runs[k], j, n; want(k); want(back ? k - 1 : k + 1); if (!r) return false;
    /* XOR runs both ways, so playing backwards costs one step too */
    if (curKey !== k) { cur = new Uint8Array(S); curKey = k; curI = -1; }
    while (curI < i) { curI++; n = curI * S; for (j = 0; j < S; j++) cur[j] ^= r[n + j]; }
    while (curI > i) { n = curI * S; for (j = 0; j < S; j++) cur[j] ^= r[n + j]; curI--; }
    for (j = 0; j < S; j++) { outP[j * 2] = hi[cur[j]]; outP[j * 2 + 1] = lo[cur[j]]; }
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tM); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MW, MH, gl.RED, gl.UNSIGNED_BYTE, outP); shown = f; return true;
  }
  var curI = -1, back = false;
  function tex(unit, min) { var t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); [[gl.TEXTURE_MIN_FILTER, min], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(function (p) { gl.texParameteri(gl.TEXTURE_2D, p[0], p[1]); }); return t; }
  var tP = tex(0, gl.LINEAR_MIPMAP_LINEAR), tM = tex(1, gl.LINEAR), fb = gl.createFramebuffer(); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, MW, MH, 0, gl.RED, gl.UNSIGNED_BYTE, null);

  /* ---------- frame ---------- */
  var track = null, sess = null, scene = 0, walk = 0, ticked = -1, tickAt = 0, cw = 0, ch = 0, W = 0, H = 0, dpr = 1, last = 0, lag = null, burst = 0, yaw = .4, keep = 1, acc = 0, cnt = 0, clear = true, ptr = { x: 9, y: 9, on: 0, to: 0, sx: 0, sy: 0 }, dead = false, spinV = 0, lastDraw = 0;
  /* The panels always stand on the glass in the picture, whatever the window's shape. The video covers the window, so a narrow window
     sees only part of its width: this works out which part for every frame, so the glass (and as much of her as fits) stays in view.
     The video and this canvas are moved by the same amount. fit: how much of the glass each display fills, on the side nearest her. */
  var pan = null, vis = 960, fit = { 1: 1, 2: 1, 3: 1 }, ease = 0, panX = "";
  function place(o) { /* o: a pose in track. centre and half width of the display, 960 px picture */
    var p = track, s = p[o + 15], F = p[o + 14], c = 480 + F * p[o + 3] / p[o + 11], q = V2 && s !== 2 ? (1 - fit[s]) * (1 - 2 * sm(380, 580, c)) * p[o + 12] : 0, z = p[o + 11] + p[o + 8] * q;
    return { q: q, c: 480 + F * (p[o + 3] + p[o] * q) / z, h: F * p[o + 12] * fit[s] / z, d: 1 - 2 * sm(380, 580, c) };
  }
  function frame() {
    if (!track) return; var sc = Math.max(cw / 960, ch / 540), i, k, was = fit[2]; vis = Math.min(960, cw / sc); pan = null; fit = { 1: 1, 2: 1, 3: 1 }; if (vis > 959) return;
    var n = track.length / 16, big = { 1: 1, 2: 1, 3: 1 }; for (i = 0; i < n; i++) { k = track[i * 16 + 15]; big[k] = Math.max(big[k], place(i * 16).h * 2); }
    for (k in fit) fit[k] = Math.min(1, Math.max(.6, (vis - 206) / big[k]), .94 * vis / big[k]);
    var L = new Float32Array(TOTAL), g = [], t = 0, R = 42; pan = new Float32Array(TOTAL);
    for (i = 0; i < TOTAL; i++) {
      var f = IDX ? IDX[i] : i + 1 > HALF ? 2 * HALF - i - 1 : i + 1, a = place((f - 1) * 16), more = Math.min(190, Math.max(0, vis - 2 * a.h - 16)), lo = a.c - a.h - 8 - (a.d < 0 ? -a.d * more : 0), hi = a.c + a.h + 8 + (a.d > 0 ? a.d * more : 0);
      L[i] = Math.max(0, Math.min(960 - vis, hi - lo > vis ? (lo + hi - vis) / 2 : Math.max(hi - vis, Math.min(lo, (960 - vis) / 2))));
    }
    for (i = -R; i <= R; i++) { g.push(Math.exp(-i * i / 392)); t += g[i + R]; }
    for (i = 0; i < TOTAL; i++) { var x = 0; for (k = -R; k <= R; k++) x += L[(i + k + TOTAL) % TOTAL] * g[k + R]; pan[i] = x / t; }
    if (scene === 2 && was !== fit[2]) dress();
  }
  function layout() {
    cw = vid.offsetWidth || innerWidth; ch = vid.offsetHeight || innerHeight; cv.style.width = cw + "px"; cv.style.height = ch + "px"; dpr = Math.min(devicePixelRatio || 1, 1.75, 1920 / cw); frame(); var w = Math.round(cw * dpr), h = Math.round(ch * dpr); if (w === W && h === H) return; W = cv.width = w; H = cv.height = h;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tP); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tP, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  function sm(a, b, x) { x = Math.max(0, Math.min(1, (x - a) / (b - a))); return x * x * (3 - 2 * x); }
  function wipe() { if (!clear) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); clear = true; } }
  function draw(time, now) {
    if (dead || !track || !mat || !sess) return; var raw = Math.max(1, Math.min(TOTAL, Math.round(time * FPS + .01) + 1)), f = IDX ? IDX[raw - 1] : raw > HALF ? 2 * HALF - raw : raw, dt = Math.min(.25, (now - last) / 1000 || .033), took = now - last; last = now; back = IDX ? (IDX[raw] || f) < f : raw >= HALF; T += dt;
    var s = 0, k; for (k in SC) if (raw >= SC[k][0] - 16 && raw <= SC[k][3]) s = +k; if (vid.offsetWidth !== cw || vid.offsetHeight !== ch) layout();
    var mid = (960 - vis) / 2, left = mid; ease = Math.min(1, ease + dt / 1.5); if (pan) left += (pan[raw - 1] - mid) * sm(0, 1, ease); k = vis > 959 ? "" : (left / (960 - vis) * 100).toFixed(3) + "% 50%"; if (k !== panX) vid.style.objectPosition = panX = k;
    if (s !== scene) { scene = s; lag = null; if (s) { dress(); burst = .8; } }
    if (!s) return wipe(); var show = sm(SC[s][0], SC[s][1], raw) * (1 - sm(SC[s][2], SC[s][3], raw)), cut = matte(f); if (show <= 0) return wipe(); if (!cut && Math.abs(shown - f) > 4) return wipe(); /* a late outline may stand in for a moment */
    var o = (f - 1) * 16, p = track, S = p[o + 13], F = p[o + 14], asp = p[o + 12] / S, C = [p[o + 3], p[o + 7], p[o + 11]], sc = Math.max(cw / 960, ch / 540), M = [p[o], p[o + 4], p[o + 8], p[o + 1], p[o + 5], p[o + 9], p[o + 2], p[o + 6], p[o + 10], C[0], C[1], C[2]];
    if (vis < 959 && V2 && s !== 2) { var q = place(o).q; for (k = 0; k < 3; k++) C[k] = M[9 + k] += M[k] * q; S *= fit[s]; }
    if (!lag) lag = C.slice(); var e = 1 - Math.exp(-dt * 3.2), d = [0, 0, 0]; for (var i = 0; i < 3; i++) lag[i] += (C[i] - lag[i]) * e; for (i = 0; i < 3; i++) d[i] = (M[i * 3] * (lag[0] - C[0]) + M[i * 3 + 1] * (lag[1] - C[1]) + M[i * 3 + 2] * (lag[2] - C[2])) / S;
    burst *= Math.exp(-dt * 2); spinV += (.3 - spinV) * (1 - Math.exp(-dt * 1.5)); yaw += dt * spinV; ptr.on += (ptr.to - ptr.on) * (1 - Math.exp(-dt * 7));
    /* pointer onto the panel */
    var a = (ptr.sx / sc + left - 480) / F, b = ((ptr.sy - ch / 2) / sc) / F, nn = M[6] * C[0] + M[7] * C[1] + M[8] * C[2], den = M[6] * a + M[7] * b + M[8], kk = nn / (den || 1), wx = a * kk - C[0], wy = b * kk - C[1], wz = kk - C[2]; ptr.x = (M[0] * wx + M[1] * wy + M[2] * wz) / S; ptr.y = (M[3] * wx + M[4] * wy + M[5] * wz) / S;
    var L = sess.path.length; walk += dt * Math.max(5, L / 26); if (walk > L + 5) { walk = 0; ticked = -1; }
    if (T > tickAt && s < 3) { i = Math.min(L - 1, walk | 0); while (i > ticked && !sess.path[i].ev.length) i--; if (i > ticked) { ticked = i; tickAt = T + 2.8; ticker(i); } }
    var V = [2 * sc / cw, 2 * sc / ch, vis < 959 ? -1 - 2 * sc * left / cw : -960 * sc / cw, -540 * sc / ch], cam = [F, 0, 0, 0], solid = s === 3 ? .25 : .7, cy = Math.cos(yaw), sn = Math.sin(yaw), ct = Math.cos(-.35), st = Math.sin(-.35), spin, at, fig;
    if (s === 2) { var t1 = .16 * Math.sin(T * .7), t2 = .2 * Math.cos(T * .55), z = T * .05, cz = Math.cos(z), sz = Math.sin(z); spin = [cz, sz, t1, -sz, cz, t2, -t1 * cz + t2 * sz, -t2 * cz - t1 * sz, 1]; at = [.009, .073, -.03]; fig = 1; }
    else { spin = [cy, st * sn, -ct * sn, 0, ct, st, sn, -st * cy, ct * cy]; at = s === 1 && V2 ? [.2, -.02, -.4] : s === 1 ? [.05, -.05, -.45] : [.83, -.06, -.6]; fig = s === 1 ? 1 : .62; if (s === 1) { var lt = .2; spin = [cy, sn * lt * .9, -sn, 0, 1, lt, sn, -cy * lt, cy]; }
      if (s === 3 && V2) { var sw = .42 * Math.sin(T * .45) + (ptr.down ? 0 : 0), sc2 = Math.cos(sw), ss2 = Math.sin(sw); spin = [sc2, ss2 * .16, -ss2, 0, 1, .16, ss2, -sc2 * .16, sc2]; at = [0, 0, -.28]; fig = 1; } }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    function com(P) { gl.useProgram(P.p); gl.uniformMatrix4x3fv(P.uM, false, M); gl.uniform4fv(P.uCam, cam); gl.uniform4fv(P.uView, V); gl.uniform1f(P.uS, S); gl.uniform1f(P.uT, T); }
    com(GP); gl.bindVertexArray(qv); (s === 2 ? [[-1.08 * fit[2], 1.07, 1.1 * fit[2], 1.07 + .43 * fit[2]]] : V2 ? [] : [[-asp, -1, asp, 1]]).forEach(function (r) { gl.uniform4fv(GP.uRect, r); gl.uniform1f(GP.uTint, s === 2 ? .2 : s === 3 ? .4 : .3); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); });
    com(PP); gl.uniform1f(PP.uPx, sc * dpr); gl.uniform1f(PP.uWalk, walk); gl.uniform1f(PP.uKeep, keep); gl.uniform1f(PP.uBurst, burst); gl.uniform1f(PP.uFig, fig); gl.uniform1i(PP.uN, NF); gl.uniformMatrix3fv(PP.uSpin, false, spin); gl.uniform3fv(PP.uAt, at); gl.uniform3fv(PP.uLag, d); gl.uniform4f(PP.uPtr, ptr.x, ptr.y, ptr.on, 0); gl.uniform1f(PP.uSolid, solid);
    gl.bindVertexArray(va); gl.drawArrays(gl.POINTS, 0, N); gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tP); gl.generateMipmap(gl.TEXTURE_2D);
    gl.useProgram(CP.p); gl.uniform1i(CP.uP, 0); gl.uniform1i(CP.uMat, 1); gl.uniform4fv(CP.uView, V); gl.uniform1f(CP.uShow, show); gl.uniform1f(CP.uCut, 1); gl.uniform1f(CP.uSolid, solid); gl.bindVertexArray(ev); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindVertexArray(null); clear = false; lastDraw = raw;
    if (took < 250) { acc += took; if (++cnt >= 60) { if (acc / cnt > 48 && keep > .45) keep = Math.max(.45, keep * .82); acc = cnt = 0; } }
  }
  /* one drawing for each picture the video shows */
  function start() {
    layout(); document.body.appendChild(cv);
    if (vid.requestVideoFrameCallback) (function on() { vid.requestVideoFrameCallback(function (n, m) { on(); if (!document.hidden) draw(m.mediaTime, n); }); })();
    else (function on() { requestAnimationFrame(function (n) { on(); if (n - last > 28) draw(vid.currentTime, n); }); })();
  }
  addEventListener("resize", layout);
  addEventListener("pointermove", function (e) { if (ptr.down) spinV = Math.max(-4, Math.min(4, (e.clientX - ptr.sx) * .4)); ptr.sx = e.clientX; ptr.sy = e.clientY; if (e.pointerType === "mouse") ptr.to = 1; }, { passive: true });
  addEventListener("pointerdown", function (e) { ptr.down = 1; ptr.sx = e.clientX; ptr.sy = e.clientY; ptr.to = 1; }, { passive: true });
  ["pointerup", "pointercancel"].forEach(function (t) { addEventListener(t, function (e) { ptr.down = 0; if (e.pointerType !== "mouse") ptr.to = 0; }, { passive: true }); }); document.addEventListener("pointerleave", function () { ptr.to = 0; });
  cv.addEventListener("webglcontextlost", function () { dead = true; cv.remove(); });
  addEventListener("s64:session", function (e) { var was = sess; sess = e.detail; if (was && scene) dress(); });

  function script(src) { return new Promise(function (ok, no) { var s = document.createElement("script"); s.src = BASE + src; s.onload = ok; s.onerror = no; document.head.appendChild(s); }); }
  function load() {
    /* the page's own live cube already reads this feed every 30 s, so this one asks far less often */
    window.S64_FEED = window.S64_FEED || { gas: "https://script.google.com/macros/s/AKfycbyzkQxLR5miUXP6oDw-1AR1GIjgpzlw9iLw0gO_ZTeLfL849LWbNX7WVz_kf7yLWBKA_w/exec", poll: 120000, base: BASE, quiet: true };
    var face = new FontFace("S64 Sans", "url(" + BASE + "fonts/instrument-sans.woff2)", { weight: "400 700" }); document.fonts.add(face);
    Promise.all([fetch(BASE + (V2 ? "home/track2.bin?v=4" : "home/track.bin?v=2")).then(function (r) { if (!r.ok) throw 0; return r.arrayBuffer(); }), fetch(BASE + (V2 ? "home/matte2.json?v=3" : "home/matte.json?v=1")).then(function (r) { return r.json(); }), fetch(BASE + (V2 ? "home/matte2.bin?v=3" : "home/matte.bin?v=1")).then(function (r) { if (!r.ok) throw 0; return r.arrayBuffer(); }), face.load().catch(function () {}), script("js/ash-radian.js")]).then(function (r) {
      track = new Float32Array(r[0]); mat = r[1]; if (mat.idx) { IDX = mat.idx; FPS = mat.fps; TOTAL = mat.total; SC = mat.scenes; } blob = new Uint8Array(r[2]); start(); return script("js/session-feed.js?v=4");
    }).catch(function (e) { console.warn("home stage", e); });
  }
  window.__homeStage = function () { return { frame: lastDraw, scene: scene, src: sess && sess.source, keep: keep, matte: shown, runs: Object.keys(runs), vis: Math.round(vis), pan: panX, clear: clear }; };
  if (document.readyState === "complete") setTimeout(load, 400); else addEventListener("load", function () { setTimeout(load, 400); });
})();
