/* Shell 64 stage: the video, and a volume of particles standing inside the glass screen behind her.
   stage/stage-hd.mp4 is one picture in three strips: the footage (1920x1088), her matte at half size (960x544), and the frame
   number as ten black or white blocks (16 rows). The shaders read the frame number from the picture itself and look up that
   frame in stage/track.bin (camera 3x4, then where the words and the cube stand), so nothing can drift from the video.
   Space: the glass is x -1.82..1.82, y -1..1 (down), z 0 at its side edges; +z goes into the tunnel. */
(function () {
  "use strict";
  var F = 1510.01, GA = 1.8206, KZ = 0.13816, FPS = 24, FRAMES = 722, VW = 1920, VH = 1088, TH = 1648, ROW = 20;
  var $ = function (id) { return document.getElementById(id); };
  var cv = $("stage"), vid = $("stage-video"), hotW = $("mode-weight"), hotR = $("mode-reflex");
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches, small = Math.min(innerWidth, innerHeight) < 600;
  var gl = cv.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
  function fail(e) { if (e) console.warn("stage", e); document.documentElement.classList.add("no-stage"); done(); }
  function done() { document.documentElement.classList.add("ready"); }
  if (!gl) return fail("no WebGL2");

  /* ---------- shaders ---------- */
  var POSE = `
uniform highp sampler2D uVid,uPose;uniform vec4 uView;
int frame(){int f=0;for(int b=0;b<10;b++)if(texelFetch(uVid,ivec2(32+64*b,1640),0).g>.5)f|=1<<b;return min(f,${FRAMES - 1});}
mat4x3 pose(){int f=frame();
  vec4 a=texelFetch(uPose,ivec2(0,f),0),b=texelFetch(uPose,ivec2(1,f),0),c=texelFetch(uPose,ivec2(2,f),0);
  return mat4x3(a.x,b.x,c.x,a.y,b.y,c.y,a.z,b.z,c.z,a.w,b.w,c.w);}
vec4 project(vec3 q){vec2 px=vec2(960.,544.)*q.z+${F}*q.xy;return vec4((px*uView.xy+uView.zw*q.z)*vec2(1.,-1.),0.,q.z);}
float glassZ(float x){return ${KZ}*(1.-x*x/${(GA * GA).toFixed(4)});}`;
  var VS = `#version 300 es
precision highp float;precision highp int;
layout(location=0) in vec3 aA;layout(location=1) in vec4 aCA;layout(location=2) in vec3 aB;layout(location=3) in vec4 aCB;layout(location=4) in vec3 aM;
${POSE}
uniform float uTS,uT,uPx,uWalk,uQ,uBurst,uWave,uKeep,uCubeS,uPack,uOut;uniform int uCube;uniform mat3 uSpin;uniform vec3 uAt;uniform vec4 uPtr;uniform vec3 uWaveC;
out vec4 vC;
float h1(float n){return fract(sin(n*12.9898)*43758.5453);}
vec3 swirl(vec3 p,float t){return vec3(sin(p.y*3.1+t*1.3)+cos(p.z*2.3-t),sin(p.z*2.7+t*1.1)+cos(p.x*2.9+t*.7),sin(p.x*3.3-t*.9)+cos(p.y*2.1+t*1.2));}
void main(){
  float id=float(gl_VertexID),r=h1(id*.317+.7),r2=h1(id*.733+.2);
  if(r2>uKeep){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=0.;return;}
  bool cube=gl_VertexID<uCube;
  float m=clamp((uT-aM.y-r*.55)/1.15,0.,1.);m=m*m*(3.-2.*m);
  float fly=sin(m*3.14159);vec3 p=mix(aA,aB,m);
  int now=frame();float sd=texelFetch(uPose,ivec2(3,now),0).w;int late=max(0,now-int(max(0.,r-.8)*180.*sd*(1.-sd)));vec4 lay=texelFetch(uPose,ivec2(3,late),0),cub=texelFetch(uPose,ivec2(4,late),0);vec3 at=cub.xyz+uAt;vec4 col=mix(aCA,aCB,m);float glow=1.,size=.75+.6*r;
  if(cube){
    /* the maze: haze snaps to the grid that the chosen bit width allows */
    if(aM.x<-.5&&uQ>0.){vec3 g=(floor(p*uQ)+.5)/uQ;p=mix(p,g,.85);}
    p+=swirl(p*2.,uT)*.05*fly;
    float len=length(p)+1e-4;p*=1.+uBurst*(.35+r*1.5)*(.4+.6*sin(len*9.-uT*3.));
    if(aM.x>=0.){float d=uWalk-aM.x;glow=.55+2.6*exp(-max(d,0.)*.22)*step(-.2,d)+.35*step(0.,d);if(aM.z>.5){size*=1.35;glow*=1.1+.35*sin(uT*2.6+aM.x);}if(abs(d)<.7)size*=1.7;}
    float w=len*1.25-uWave*2.4;glow+=2.2*exp(-w*w*70.)*step(.001,uWave)*(1.-uWave);
    /* the outer frame is the original file's volume; the maze inside takes up the Shell 64 file's share of it */
    if(aM.x>-.2||aM.x<-.5)p*=uPack;
    p=uSpin*p*uCubeS*cub.w+at;
  }else{
    vec3 c=(at-vec3(lay.xy,0.))/lay.z+(vec3(r,r2,h1(id*.51))-.5)*.5;
    p=mix(p,c,fly*aM.z*.75);p+=swirl(p*1.7+r,uT*.8)*.07*fly;
    if(aM.x<-1.5){p.x=mod(p.x+uT*(.008+.02*r)+1.8,3.6)-1.8;p.y+=.05*sin(uT*.4+r*40.);glow=.4+.6*sin(uT*(.6+r)+r2*30.);}
    else{p.xy=p.xy*lay.z*uTS+lay.xy+vec2(-1.66,.11)*lay.z*(1.-uTS);p.z*=lay.z;size*=mix(1.,lay.z,.8);p+=vec3(sin(uT*1.1+r*50.),cos(uT*1.3+r2*50.),sin(uT*.9+r*80.)*4.)*.0011;p.z+=glassZ(p.x);glow=.86+.3*sin(uT*1.7+p.x*3.+r*6.);}
    float w=distance(p,uWaveC)-uWave*3.2;glow+=1.4*exp(-w*w*40.)*step(.001,uWave)*(1.-uWave);
  }
  /* your finger parts them */
  vec2 dp=p.xy-uPtr.xy;float pd=length(dp)+1e-4,pu=uPtr.z*exp(-pd*pd*26.);p.xy+=dp/pd*pu*.13;p.z-=pu*.22*r;glow+=pu*.7;
  mat4x3 M=pose();vec3 q=M*vec4(p,1.);gl_Position=project(q);
  /* seen through the glass: fade where the line of sight misses the frame */
  mat3 R=mat3(M);vec3 C=-transpose(R)*M[3];float k=C.z/(C.z-p.z);vec2 g=mix(C.xy,p.xy,clamp(k,0.,4.));
  if(p.z<.02)g=p.xy;
  float in_=smoothstep(1.79,1.72,abs(g.x))*smoothstep(-.97,-.93,g.y)*smoothstep(.97,.92,g.y);
  float px=uPx*size*${F}/q.z*.0046,sz=max(px,1.25);
  gl_PointSize=min(sz,uPx*9.);vC=vec4(col.rgb*glow,col.a*in_*uOut*min(1.,px*px/(sz*sz))*(1.+.4*fly));
}`;
  var FS = `#version 300 es
precision mediump float;in vec4 vC;out vec4 o;
void main(){float d=length(gl_PointCoord-.5);float a=vC.a*smoothstep(.5,.12,d);o=vec4(vC.rgb*a,0.);}`;
  var QVS = `#version 300 es
precision highp float;layout(location=0) in vec2 aP;out vec2 vU;${POSE}uniform vec4 uRect;
void main(){vU=aP;vec3 p=vec3(mix(uRect.xy,uRect.zw,aP),0.);p.z=glassZ(p.x);gl_Position=project(pose()*vec4(p,1.));}`;
  var QFS = `#version 300 es
precision mediump float;in vec2 vU;uniform sampler2D uTex;out vec4 o;void main(){o=texture(uTex,vU);}`;
  var CVS = `#version 300 es
precision highp float;out vec2 vS;void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1)*2.;vS=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
  var CFS = `#version 300 es
precision highp float;in vec2 vS;uniform sampler2D uVid,uPart;uniform vec4 uView;uniform vec2 uRes;uniform float uLight;out vec4 o;
void main(){
  vec2 ndc=vec2(vS.x,1.-vS.y)*2.-1.,px=(ndc-uView.zw)/uView.xy;
  vec2 uv=clamp(px,vec2(.5),vec2(1919.5,1087.5));
  vec3 bg=texture(uVid,uv/vec2(1920.,${TH}.)).rgb;float m=texture(uVid,(clamp(uv*.5,vec2(1.),vec2(959.,543.))+vec2(0.,1088.))/vec2(1920.,${TH}.)).g;
  vec4 p=textureLod(uPart,vS,0.);
  vec3 b1=textureLod(uPart,vS,2.6).rgb,b2=textureLod(uPart,vS,4.4).rgb,b3=textureLod(uPart,vS,6.).rgb;
  float back=1.-m,edge=m*(1.-m)*4.;
  vec3 c=bg*(1.-p.a*back);
  c+=(p.rgb+(b1*.5+b2*.55)*(1.-p.a))*back;
  c+=b2*edge*.6+b3*bg*m*2.6*uLight;                       /* light wrapping her outline and falling on her */
  c+=b3*bg*back*1.6*uLight;                                /* and on the concrete */
  if(px.y>1087.)c*=clamp(1.-(px.y-1087.)/90.,0.,1.);
  c=mix(c,1.-exp(-c*1.25),smoothstep(.7,1.6,max(c.r,max(c.g,c.b))));
  o=vec4(c,1.);
}`;
  function prog(v, f) {
    var p = gl.createProgram();
    [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(function (x) {
      var s = gl.createShader(x[0]); gl.shaderSource(s, x[1]); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    });
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) { var a = gl.getActiveUniform(p, i).name; u[a] = gl.getUniformLocation(p, a); }
    return { p: p, u: u };
  }
  var PP, QP, CP;
  try { PP = prog(VS, FS); QP = prog(QVS, QFS); CP = prog(CVS, CFS); } catch (e) { return fail(e); }

  /* ---------- particles ---------- */
  var N = small ? 64000 : 92000, NC = Math.round(N * .5), blocks = {}, used = NC;
  var A = new ArrayBuffer(N * 16), B = new ArrayBuffer(N * 16), Af = new Float32Array(A), Bf = new Float32Array(B), Au = new Uint8Array(A), Bu = new Uint8Array(B), Mt = new Float32Array(N * 3);
  function block(name, share) { var n = Math.round(N * share); blocks[name] = [used, n]; used += n; }
  block("main", .33); block("tick", .1); block("dust", .06); N = used;
  var va = gl.createVertexArray(), bA = gl.createBuffer(), bB = gl.createBuffer(), bM = gl.createBuffer();
  gl.bindVertexArray(va);
  [[bA, A, 0], [bB, B, 2]].forEach(function (x) {
    gl.bindBuffer(gl.ARRAY_BUFFER, x[0]); gl.bufferData(gl.ARRAY_BUFFER, x[1], gl.DYNAMIC_DRAW);
    gl.vertexAttribPointer(x[2], 3, gl.FLOAT, false, 16, 0); gl.vertexAttribPointer(x[2] + 1, 4, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.enableVertexAttribArray(x[2]); gl.enableVertexAttribArray(x[2] + 1);
  });
  gl.bindBuffer(gl.ARRAY_BUFFER, bM); gl.bufferData(gl.ARRAY_BUFFER, Mt, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(4, 3, gl.FLOAT, false, 12, 0); gl.enableVertexAttribArray(4);
  gl.bindVertexArray(null);

  var T = 0, rnd = Math.random;
  /* give a range of particles somewhere new to be; they fly there from wherever they were going */
  function retarget(from, n, put, pull) {
    Af.set(Bf.subarray(from * 4, (from + n) * 4), from * 4);
    var o = { x: 0, y: 0, z: 0, c: [0, 0, 0], a: 0, s: -1, e: 0 };
    for (var i = 0; i < n; i++) {
      var k = from + i, j = k * 4, b = k * 16 + 12; o.s = -1; o.e = pull || 0; put(i, n, o);
      Bf[j] = o.x; Bf[j + 1] = o.y; Bf[j + 2] = o.z; Bu[b] = o.c[0]; Bu[b + 1] = o.c[1]; Bu[b + 2] = o.c[2]; Bu[b + 3] = Math.max(0, Math.min(255, o.a * 255));
      Mt[k * 3] = o.s; Mt[k * 3 + 1] = T; Mt[k * 3 + 2] = o.e;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bA); gl.bufferSubData(gl.ARRAY_BUFFER, from * 16, Au, from * 16, n * 16);
    gl.bindBuffer(gl.ARRAY_BUFFER, bB); gl.bufferSubData(gl.ARRAY_BUFFER, from * 16, Bu, from * 16, n * 16);
    gl.bindBuffer(gl.ARRAY_BUFFER, bM); gl.bufferSubData(gl.ARRAY_BUFFER, from * 12, Mt, from * 3, n * 3);
  }
  var ICE = [104, 190, 255], BLUE = [58, 120, 235], GOLD = [226, 178, 108], TEAL = [112, 226, 210], CORAL = [255, 124, 98], PALE = [236, 240, 255], DIM = [120, 164, 214];
  var CAT = { stage: TEAL, tool: GOLD, emotion: CORAL, jots_game: [240, 208, 140], realtime_feed: [150, 214, 255], presence: [190, 160, 255], shell64: GOLD };
  var DEEP = { x: 0, y: 0, z: 0 };

  /* the session: its walk as a tube of light, its events as knots on it, its walls as haze */
  function buildCube(m) {
    var P = m.path, L = P.length, ev = [], S = Math.max(m.w, m.h, m.d), cx = (m.w - 1) / 2, cy = (m.h - 1) / 2, cz = (m.d - 1) / 2, W = [[], [], []];
    P.forEach(function (n, i) { if (n.ev.length) ev.push(i); }); m.walls.forEach(function (w) { W[w.k].push(w); });
    var nT = Math.round(NC * .36), nE = ev.length ? Math.round(NC * .2) : 0, nX = Math.round(NC * .08);
    retarget(0, NC, function (i, n, o) {
      if (i < nT) {
        var f = (i + rnd()) / nT * (L - 1), k = Math.min(L - 2, f | 0), t = f - k, p = P[k], q = P[k + 1], th = rnd() * 6.283, r = .07 * Math.sqrt(rnd());
        var jump = Math.abs(p.x - q.x) + Math.abs(p.y - q.y) + Math.abs(p.z - q.z) > 1; if (jump) t = Math.round(t);
        var u = r * Math.cos(th), v = r * Math.sin(th), ax = p.x !== q.x ? 0 : p.y !== q.y ? 1 : 2;
        o.x = p.x + (q.x - p.x) * t + (ax ? u : 0); o.y = p.y + (q.y - p.y) * t + (ax === 1 ? 0 : ax ? v : u); o.z = p.z + (q.z - p.z) * t + (ax === 2 ? 0 : v);
        o.c = ICE; o.a = .5; o.s = f;
      } else if (i < nT + nE) {
        var s = ev[(i - nT) % ev.length], e = P[s].ev[((i - nT) / ev.length | 0) % P[s].ev.length], a = rnd() * 6.283, z = rnd() * 2 - 1, R = .24 + .02 * rnd(), g = Math.sqrt(1 - z * z);
        /* the shell of each knot is cut open by its Shell 64 angle: 45 degrees is a full lune */
        var tilt = e.deg * Math.PI / 180, X = g * Math.cos(a) * R, Y = z * R, Z = g * Math.sin(a) * R;
        if (rnd() < .3) { X *= .35; Y *= .35; Z *= .35; }
        o.x = P[s].x + X * Math.cos(tilt * 2) - Y * Math.sin(tilt * 2); o.y = P[s].y + X * Math.sin(tilt * 2) + Y * Math.cos(tilt * 2); o.z = P[s].z + Z;
        o.c = CAT[e.cat] || PALE; o.a = .5; o.s = s; o.e = 1;
      } else if (i < nT + nE + nX) {
        /* the twelve edges */
        var ax2 = rnd() * 3 | 0, w = [rnd() < .5 ? -.5 : S - .5, rnd() < .5 ? -.5 : S - .5, rnd() < .5 ? -.5 : S - .5]; w[ax2] = rnd() * S - .5;
        o.x = w[0] - (S - 1) / 2 + cx; o.y = w[1] - (S - 1) / 2 + cy; o.z = w[2] - (S - 1) / 2 + cz; o.c = ICE; o.a = .4; o.s = -.25;
      } else {
        var q2 = rnd(), K = q2 < .62 && W[0].length ? W[0] : q2 < .85 && W[1].length ? W[1] : W[2].length ? W[2] : W[0], c = K[rnd() * K.length | 0], b = rnd() < .6 ? (rnd() < .5 ? -.46 : .46) : rnd() * .92 - .46, d = rnd() * .92 - .46, sw = rnd() < .5; if (sw) { var tm = b; b = d; d = tm; }
        o.x = c.x + c.n[0] * .5 + (c.n[0] ? 0 : b); o.y = c.y + c.n[1] * .5 + (c.n[1] ? 0 : c.n[0] ? b : d); o.z = c.z + c.n[2] * .5 + (c.n[2] ? 0 : d);
        o.c = BLUE; o.a = K === W[0] ? .24 : .13; o.s = -1;
      }
      o.x = (o.x - cx) / S; o.y = -(o.y - cy) / S; o.z = (o.z - cz) / S;
    });
    walk = 0; ticked = -1; sess = m;
  }

  /* ---------- words made of particles ---------- */
  var tc = document.createElement("canvas"), tx = tc.getContext("2d", { willReadFrequently: true });
  var FONT = '"Instrument Sans",system-ui,sans-serif';
  /* items: {t:text, x, y (baseline), h:em size, c:colour, w:weight, a:alpha, max:width} or {rect:[x,y,w,h], c, a, z:depth}; units are glass units */
  function ink(items) {
    var out = [], SC = 260;
    items.forEach(function (it) {
      if (it.rect) { out.push({ it: it, n: it.rect[2] * it.rect[3] * SC * SC * (it.d || .35) }); return; }
      var px = Math.max(14, it.h * SC); tx.font = (it.w || 600) + " " + px + "px " + FONT; tx.letterSpacing = (it.ls || 0) * px + "px";
      var w = tx.measureText(it.t).width, k = it.max && w > it.max * SC ? it.max * SC / w : 1; px *= k;
      tc.width = Math.min(1600, Math.ceil(w * k) + 8); tc.height = Math.ceil(px * 1.4);
      tx.font = (it.w || 600) + " " + px + "px " + FONT; tx.letterSpacing = (it.ls || 0) * px + "px"; tx.fillStyle = "#fff"; tx.fillText(it.t, 2, px);
      var d = tx.getImageData(0, 0, tc.width, tc.height).data, pts = [];
      for (var i = 0, n = tc.width * tc.height; i < n; i++) if (d[i * 4 + 3] > 110) pts.push(i % tc.width, i / tc.width | 0);
      if (pts.length) out.push({ it: it, pts: pts, base: px, sc: SC, n: pts.length / 2 * (it.d || 1) });
    });
    return out;
  }
  function setBlock(name, items, pull) {
    var b = blocks[name], list = ink(items), sum = list.reduce(function (s, l) { return s + l.n; }, 0) || 1, at = 0, plan = [];
    list.forEach(function (l) { var n = Math.floor(l.n / sum * b[1]); plan.push([at, at + n, l]); at += n; });
    var pi = 0;
    retarget(b[0], b[1], function (i, n, o) {
      while (pi < plan.length - 1 && i >= plan[pi][1]) pi++;
      var e = plan[pi]; if (!e || i >= e[1]) { o.a = 0; o.x = -1 + rnd(); o.y = rnd() - .5; o.z = .5; return; }
      var l = e[2], it = l.it, over = Math.max(1, b[1] / sum);
      if (it.rect) {
        var r = it.rect, bx = rnd(), by = rnd(), bz = rnd(), f = rnd() * 3 | 0; /* a solid bar, denser at its faces */
        if (it.hollow) { if (f === 0) bx = bx < .5 ? 0 : 1; else by = by < .5 ? 0 : 1; if (f === 2) bz = bz < .5 ? 0 : 1; }
        o.x = r[0] + bx * r[2]; o.y = r[1] + by * r[3]; o.z = (it.z || 0) + (bz - .5) * .1;
      } else {
        var q = (i * 7919 % (l.pts.length / 2)) * 2;
        o.x = it.x + (l.pts[q] - 2 + rnd()) / l.sc; o.y = it.y + (l.pts[q + 1] - l.base + rnd()) / l.sc; o.z = (it.z || 0) + (rnd() - .5) * (it.th || .016);
      }
      o.c = it.c || PALE; o.a = (it.a || .8) * Math.min(1, 1.15 / Math.sqrt(over));
    }, pull);
  }
  retarget(blocks.dust[0], blocks.dust[1], function (i, n, o) { o.x = rnd() * 3.6 - 1.8; o.y = rnd() * 1.7 - .8; o.z = .15 + rnd() * 2.6; o.c = rnd() < .2 ? GOLD : ICE; o.a = .16; o.s = -2; });

  /* ---------- what the calculator says ---------- */
  var view = null, sess = null, walk = 0, ticked = -1, tickAt = 0, burst = 0, wave = 0, waveOn = 0, qNow = 0, qTo = 64, pack = 1, packTo = 1, wide = true;
  var LX = -1.66;
  function textFor(v) {
    var L = [], k = wide ? 1 : 1.35, w = wide ? 1.22 : 1.5;
    if (v.mode === "weight") {
      /* the file you download, over the same file in Shell 64. Both bars share one scale. */
      var top = Math.max(1, v.share), full = w * .98 / top, out = w * .98 * v.share / top, G = GOLD, B = wide ? 1 : 1.15;
      L.push({ t: "Weight file, " + v.type, x: LX, y: -.52, h: .092 * B, c: DIM, w: 550, a: .95, max: w }, { t: v.src, x: LX - .01, y: -.305, h: .225 * B, w: 650, max: w });
      L.push({ rect: [LX, -.255, full, .07], c: ICE, a: .7, d: .5, z: .03 });
      L.push({ t: "Shell 64 file", x: LX, y: -.055, h: .092 * B, c: G, w: 600, a: .95 }, { t: v.out, x: LX - .01, y: .185, h: .27 * B, c: [255, 206, 132], w: 650, max: w });
      L.push({ rect: [LX, .235, full, .07], c: BLUE, a: .45, hollow: 1, d: .3, z: .03 }, { rect: [LX, .235, out, .07], c: G, a: .8, d: .6, z: .03 });
      L.push({ t: v.by, x: LX, y: .455, h: (wide ? .135 : .19), c: v.smaller ? TEAL : CORAL, w: 650, max: w });
      if (wide) L.push({ t: v.saved + ", same exact weights", x: LX, y: .57, h: .08, c: DIM, w: 550, a: .95, max: w });
    } else {
      var tk = v.tokens.slice(0, 9), n = Math.max(3, tk.length), st = Math.min(.42, w / n), h = Math.min(.3 * k, st * 1.35);
      L.push({ t: "Reflex", x: LX, y: -.5, h: .1 * k, c: GOLD, w: 550, a: .85 });
      tk.forEach(function (t, i) {
        var c = { Maze: ICE, Puzzle: [176, 140, 255], Envelope: TEAL, Hammer: CORAL, Stick: GOLD, Knife: [255, 90, 140], Scissors: [255, 170, 90] }[t.tool] || PALE, x = LX + i * st;
        L.push({ t: t.ch, x: x, y: -.21, h: h, c: PALE, w: 650 });
        /* its angle, on a scale of 45 degrees each way */
        L.push({ rect: [x, -.13, st * .8, .02], c: BLUE, a: .4, d: .5 }, { rect: [x + st * .4 + Math.max(-1, Math.min(1, t.deg / 45)) * st * .39 - .012, -.165, .024, .09], c: c, a: .95, d: 1.2, z: -.02 });
        if (wide || tk.length < 6) L.push({ t: t.state, x: x, y: .02, h: Math.min(.085 * k, st * .26), c: c, w: 550, a: .95 });
      });
      if (v.tokens.length > 9) L.push({ t: "and " + (v.tokens.length - 9) + " more", x: LX, y: .13, h: .08 * k, c: DIM, a: .8 });
      var eq = tk.length && v.tokens[v.tokens.length - 1].ch === "=";
      L.push({ t: v.answer != null ? (eq ? "" : "= ") + v.answer : v.field, x: LX, y: .36, h: .27 * k, c: v.answer != null ? PALE : GOLD, w: 650, max: w });
      L.push({ t: v.answer != null ? "Field " + v.field : v.tokens.length + " states in one field", x: LX, y: .52, h: .088 * k, c: DIM, w: 550, a: .85, max: w });
    }
    return L;
  }
  function draw(pull) { if (view) setBlock("main", textFor(view), pull); }
  var pend = 0, first = true;
  window.addEventListener("s64:view", function (e) {
    view = e.detail; qTo = view.mode === "weight" ? view.levels : 64; packTo = view.mode === "weight" ? Math.cbrt(view.share) : 1; if (view.user && view.mode === "weight") pack = 1.12;
    paintButtons(); clearTimeout(pend);
    pend = setTimeout(function () {
      draw(first || !view.user ? .25 : 1);
      if (view.user) { burst = Math.max(burst, { preset: 1, convert: .55, reflex: .75, weight: .6 }[view.op] || .3); wave = .001; waveOn = 1; }
      first = false;
    }, first ? 0 : view.op === "weight" ? 140 : 0);
  });
  window.addEventListener("s64:session", function (e) { buildCube(e.detail); wave = .001; waveOn = 1; });
  window.addEventListener("s64:others", function () { burst = Math.max(burst, .35); wave = .001; waveOn = 1; });

  function brief(t) { if (t.length <= 20) return t; t = t.slice(0, 21); return t.slice(0, Math.max(8, t.lastIndexOf(" "))).replace(/ (and|or|of|the)$/, ""); }
  function ticker(i) {
    var n = sess.path[i], e = n.ev[n.ev.length - 1], k = wide ? 1 : 1.4, x = LX, y = wide ? .69 : .72;
    var h = .092 * k, sw = (tx.font = "600 100px " + FONT, tx.letterSpacing = "0px", tx.measureText(e.state).width / 100 * h) + .06;
    setBlock("tick", wide ? [
      { t: (window.S64Source ? S64Source(sess) : sess.source === "live" ? "Live session" : "Example session") + ", step " + i, x: x, y: y, h: .07 * k, c: DIM, w: 550, a: .9, d: 1.2 },
      { t: e.state, x: x, y: y + .105 * k, h: h, c: GOLD, w: 600, a: .95, d: 1.2 },
      { t: brief(e.label) + (e.detail && e.detail.length < 14 ? " " + e.detail : ""), x: x + sw, y: y + .105 * k, h: h, c: CAT[e.cat] || PALE, w: 650, max: 1.25 - sw, d: 1.2 }] : [{ t: brief(e.label), x: x, y: y + .06, h: .13, c: CAT[e.cat] || PALE, w: 650, max: 1.4, d: 1.2 }], .1);
  }

  /* ---------- the two buttons in the picture ---------- */
  var RECT = [1.222, -.925, 1.722, -.775], bt = document.createElement("canvas"), bg2 = bt.getContext("2d"), bTex = gl.createTexture(), bw = 640, bh = 192, hover = "";
  bt.width = bw; bt.height = bh;
  function paintButtons() {
    var g = bg2, on = view ? view.mode : "weight", sx = bw / (RECT[2] - RECT[0]), sy = bh / (RECT[3] - RECT[1]);
    g.clearRect(0, 0, bw, bh);
    [["weight", "Weights", 1.2275, 1.487], ["reflex", "Reflex", 1.4985, 1.7145]].forEach(function (b) {
      var x = (b[2] - RECT[0]) * sx, w = (b[3] - b[2]) * sx, y = (-.9145 - RECT[1]) * sy, h = .121 * sy, act = on === b[0];
      g.beginPath(); g.roundRect(x, y, w, h, 24); g.fillStyle = act ? "#c9a063" : hover === b[0] ? "#31475c" : "#1d2a36"; g.fill();
      if (!act) { g.lineWidth = 3; g.strokeStyle = "#3c5166"; g.stroke(); }
      g.fillStyle = act ? "#120d06" : "#e9eef5"; g.font = "600 56px " + FONT; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(b[1], x + w / 2, y + h / 2 + 3);
    });
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, bTex); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bt); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }
  var qv = gl.createVertexArray(); gl.bindVertexArray(qv); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  var strip = []; for (var s0 = 0; s0 <= 8; s0++) strip.push(s0 / 8, 0, s0 / 8, 1);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(strip), gl.STATIC_DRAW); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.enableVertexAttribArray(0);
  var ev0 = gl.createVertexArray(); gl.bindVertexArray(null);

  /* ---------- textures ---------- */
  function tex(unit, min) { var t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, min); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, min === gl.NEAREST ? min : gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t; }
  var tVid = tex(0, gl.LINEAR), tPose = tex(1, gl.NEAREST), tPart = tex(2, gl.LINEAR_MIPMAP_LINEAR), fb = gl.createFramebuffer(), pose = null;
  gl.activeTexture(gl.TEXTURE0); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));

  /* ---------- layout ---------- */
  var cw = 0, ch = 0, dpr = 1, scale = 1, ox = 0, view4 = [0, 0, 0, 0];
  function layout() {
    var r = cv.getBoundingClientRect(); if (!r.width) return; dpr = Math.min(window.devicePixelRatio || 1, 2, 2200 / r.width);
    var w = Math.round(r.width * dpr), h = Math.round(r.height * dpr), nw = r.width / r.height > 1.25;
    cw = r.width; ch = r.height;
    if (cv.width !== w || cv.height !== h) {
      cv.width = w; cv.height = h; gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, tPart);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); gl.generateMipmap(gl.TEXTURE_2D);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tPart, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    scale = Math.max(cw / VW, ch / VH);
    if (nw !== wide) { wide = nw; draw(.25); ticked = -1; tickAt = 0; }
  }
  addEventListener("resize", layout);
  if (window.ResizeObserver) new ResizeObserver(layout).observe(cv);
  function frameNo() { return Math.max(0, Math.min(FRAMES - 1, Math.floor((vid.currentTime || 0) * FPS + .02))); }
  function toPx(f, x, y, z) { var o = f * ROW, p = pose, X = p[o] * x + p[o + 1] * y + p[o + 2] * z + p[o + 3], Y = p[o + 4] * x + p[o + 5] * y + p[o + 6] * z + p[o + 7], Z = p[o + 8] * x + p[o + 9] * y + p[o + 10] * z + p[o + 11]; return [960 + F * X / Z, 544 + F * Y / Z]; }
  var gz = function (x) { return KZ * (1 - x * x / GA / GA); };
  /* pointer -> glass, by intersecting the line of sight with the screen */
  function toGlass(f, sx, sy) {
    var o = f * ROW, p = pose, a = (sx / scale + ox - 960) / F, b = (sy / scale - 544) / F, i, z = .07, C = [], D = [];
    for (i = 0; i < 3; i++) { C[i] = -(p[o + i] * p[o + 3] + p[o + 4 + i] * p[o + 7] + p[o + 8 + i] * p[o + 11]); D[i] = p[o + i] * a + p[o + 4 + i] * b + p[o + 8 + i]; }
    var k = (z - C[2]) / D[2]; return [C[0] + D[0] * k, C[1] + D[1] * k];
  }

  /* ---------- touch ---------- */
  var ptr = { x: 9, y: 9, on: 0, to: 0 }, yaw = .5, pitch = -.32, vyaw = .22, drag = null, sxy = null;
  cv.addEventListener("pointerdown", function (e) { drag = { x: e.clientX, y: e.clientY }; sxy = e; ptr.to = 1; vid.play && vid.paused && !still && vid.play().catch(function () {}); });
  addEventListener("pointermove", function (e) {
    if (drag) { yaw += (e.clientX - drag.x) * .008; pitch = Math.max(-1.2, Math.min(1.2, pitch - (e.clientY - drag.y) * .006)); vyaw = Math.max(-3, Math.min(3, (e.clientX - drag.x) * .35)); drag.x = e.clientX; drag.y = e.clientY; }
    if (e.target === cv) { sxy = e; ptr.to = 1; } else if (!drag) ptr.to = 0;
  }, { passive: true });
  function up(e) { if (drag && e.pointerType !== "mouse") ptr.to = 0; drag = null; }
  addEventListener("pointerup", up); addEventListener("pointercancel", up);
  [[hotW, "weight"], [hotR, "reflex"]].forEach(function (h) {
    h[0].addEventListener("pointerenter", function () { hover = h[1]; paintButtons(); }); h[0].addEventListener("pointerleave", function () { hover = ""; paintButtons(); });
  });

  /* ---------- frame ---------- */
  var last = 0, keep = 1, acc = 0, cnt = 0, got = false, newFrame = true, show = 0, run = 0;
  if (vid.requestVideoFrameCallback) (function cb() { vid.requestVideoFrameCallback(function () { newFrame = true; cb(); }); })();
  function upload(src) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tVid); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src); got = true; }
  function common(P) { gl.useProgram(P.p); gl.uniform1i(P.u.uVid, 0); if (P.u.uPose) gl.uniform1i(P.u.uPose, 1); gl.uniform4fv(P.u.uView, view4); }
  function tick(now) {
    run = 0; if (document.hidden) return; kick();
    var raw = now - last, dt = Math.min(.05, raw / 1000 || .016); last = now; if (!pose || !cw) return;
    if (vid.readyState >= 2 && (newFrame || !vid.requestVideoFrameCallback)) { try { upload(vid); } catch (e) {} newFrame = false; }
    if (!got) return;
    T += still ? dt * .15 : dt; show = Math.min(1, show + dt / 1.4);
    /* keep her and the left half of the glass in view when the window is narrower than the picture */
    var f = got && vid.readyState >= 2 ? frameNo() : 0, spare = Math.max(0, VW - cw / scale), lx = f * ROW + 12, sd = pose[lx + 3], want = 0;
    if (spare) want = (toPx(f, -1.76, 0, 0)[0] - 12) * (1 - sd) + (toPx(f, -1.66 * pose[lx + 2] + pose[lx], 0, .07)[0] - (VW - spare) * .3) * sd;
    ox = Math.max(0, Math.min(spare, want));
    view4 = [2 * scale / cw, 2 * scale / ch, -1 - 2 * ox * scale / cw, -1];
    [[hotW, 1.2275, 1.487], [hotR, 1.4985, 1.7145]].forEach(function (h) {
      var a = toPx(f, h[1], -.9145, gz(h[1])), b = toPx(f, h[2], -.7935, gz(h[2])), x = (a[0] - ox) * scale, y = a[1] * scale, w = (b[0] - a[0]) * scale, hh = (b[1] - a[1]) * scale, pad = Math.max(0, (44 - hh) / 2);
      h[0].style.transform = "translate(" + x.toFixed(1) + "px," + (y - pad).toFixed(1) + "px)"; h[0].style.width = w.toFixed(1) + "px"; h[0].style.height = (hh + pad * 2).toFixed(1) + "px";
      h[0].tabIndex = x + w < cw ? 0 : -1;
    });
    burst *= Math.exp(-dt * 1.7); if (waveOn) { wave += dt * .62; if (wave >= 1) { wave = 0; waveOn = 0; } }
    qNow += (qTo - qNow) * (1 - Math.exp(-dt * 4)); pack += (packTo - pack) * (1 - Math.exp(-dt * 1.6));
    if (!drag) { vyaw += (.2 - vyaw) * (1 - Math.exp(-dt * 1.4)); yaw += vyaw * dt * (still ? 0 : 1); pitch += (-.32 - pitch) * (1 - Math.exp(-dt * .5)); }
    ptr.on += (ptr.to - ptr.on) * (1 - Math.exp(-dt * 7)); if (sxy) { var r = cv.getBoundingClientRect(), g = toGlass(f, sxy.clientX - r.left, sxy.clientY - r.top); ptr.x = g[0]; ptr.y = g[1]; }
    if (sess) {
      walk += dt * (still ? 0 : 5.5); if (walk > sess.path.length + 6) { walk = 0; ticked = -1; }
      var i = Math.min(sess.path.length - 1, walk | 0);
      if (T > tickAt) { while (i > ticked && i >= 0 && !sess.path[i].ev.length) i--; if (i > ticked && i >= 0) { ticked = i; tickAt = T + 3.1; ticker(i); } }
    }
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), at = [pose[lx + 4], pose[lx + 5], pose[lx + 6]];
    /* particles into their own picture */
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, cv.width, cv.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    common(PP); var U = PP.u;
    gl.uniform1f(U.uT, T); gl.uniform1f(U.uPx, scale * dpr / Math.sqrt(keep)); gl.uniform1f(U.uWalk, walk); gl.uniform1f(U.uQ, qNow > 60 ? 0 : qNow); gl.uniform1f(U.uBurst, burst * .8); gl.uniform1f(U.uWave, wave);
    gl.uniform1f(U.uKeep, keep); gl.uniform1f(U.uCubeS, (wide ? 1.3 : 1.12) * (1 - .12 * burst)); gl.uniform1f(U.uOut, show); gl.uniform1f(U.uPack, pack); gl.uniform1i(U.uCube, NC); gl.uniform3f(U.uAt, 0, 0, 0); gl.uniform1f(U.uTS, wide ? 1 : 1 - .1 * sd); gl.uniform3f(U.uWaveC, at[0], at[1], at[2]);
    gl.uniform4f(U.uPtr, ptr.x, ptr.y, ptr.on, 0); gl.uniformMatrix3fv(U.uSpin, false, [cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy]);
    gl.bindVertexArray(va); gl.drawArrays(gl.POINTS, 0, N);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); common(QP); gl.uniform1i(QP.u.uTex, 3); gl.uniform4fv(QP.u.uRect, RECT); gl.bindVertexArray(qv); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 18);
    gl.disable(gl.BLEND); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, tPart); gl.generateMipmap(gl.TEXTURE_2D);
    /* footage, particles, matte */
    common(CP); gl.uniform1i(CP.u.uPart, 2); gl.uniform2f(CP.u.uRes, cv.width, cv.height); gl.uniform1f(CP.u.uLight, 1 + burst * 1.5); gl.bindVertexArray(ev0); gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (raw < 250) { acc += raw; if (++cnt >= 50) { var ms = acc / cnt; if (ms > 38 && keep > .4) keep = Math.max(.4, keep * .82); acc = cnt = 0; } }
    if (!document.documentElement.classList.contains("ready")) done();
  }
  function kick() { if (!run) run = requestAnimationFrame(tick); }
  document.addEventListener("visibilitychange", function () { last = performance.now(); if (!document.hidden && !still && vid.paused) vid.play().catch(function () {}); kick(); });
  cv.addEventListener("webglcontextlost", function () { cancelAnimationFrame(run); run = 1; fail("context lost"); });

  var img = new Image(); img.onload = function () { if (!got) upload(img); }; img.src = "stage/poster-hd.jpg";
  Promise.all([fetch("stage/track.bin?v=4").then(function (r) { if (!r.ok) throw 0; return r.arrayBuffer(); }), document.fonts ? document.fonts.load("600 40px " + FONT).catch(function () {}) : 0]).then(function (r) {
    pose = new Float32Array(r[0]); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tPose);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 5, FRAMES, 0, gl.RGBA, gl.FLOAT, pose);
    paintButtons(); layout(); draw(.25); kick();
    if (still) { vid.preload = "none"; vid.removeAttribute("autoplay"); vid.pause(); } else vid.play().catch(function () {});
  }).catch(fail);
  window.__stage = function () { return { frame: frameNo(), keep: keep, walk: walk, src: sess && sess.source, ready: got, wide: wide, scale: scale, ox: ox, N: N, burst: burst }; };
})();
