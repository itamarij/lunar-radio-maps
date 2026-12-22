{
'use strict';
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const N = 256, NN = N * N, HALF = 127.5;
const $ = s => document.querySelector(s);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const eio = p => p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
const V3 = THREE.Vector3;

// signal colour ramp: deep violet -> magenta -> orange -> white-hot (lightness rises monotonically)
const RAMP = [[0, '#14072e'], [0.16, '#2f0f5e'], [0.33, '#5e1b91'], [0.5, '#a8248f'], [0.65, '#e2405a'], [0.8, '#ff8b3d'], [0.92, '#ffd47e'], [1, '#fff8ea']];
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function rampAt(s) {
  for (let i = 1; i < RAMP.length; i++) if (s <= RAMP[i][0]) {
    const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], t = (s - a) / (b - a), A = hex(ca), B = hex(cb);
    return A.map((v, k) => Math.round(v + (B[k] - v) * t));
  }
  return hex(RAMP[RAMP.length - 1][1]);
}
// strength s (0..1) picks its colour at ci(s): mid-strength signal stays magenta, only the strongest turns orange and white
const ci = s => 0.15 + 0.85 * Math.pow(s, 2.2);
$('#rampBar').style.background = `linear-gradient(90deg, ${Array.from({ length: 21 }, (_, k) => `rgb(${rampAt(ci(k / 20)).join(',')}) ${k * 5}%`).join(', ')})`;

async function getBin(path, onBytes) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  const rd = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); n += value.length; onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

async function main() {
  let got = 0;
  const tick = b => { got += b; $('#loadTxt').textContent = `Loading terrain data, ${(got / 1e6).toFixed(1)} MB`; };
  const files = ['meta.json', 'heightmap_f32', 'hero_u8', 'pred_u8', 'truth_u8', 'mask_bits', 'lit_u2'];
  const raw = await Promise.all(files.map(f => getBin(f.endsWith('.json') ? 'data/' + f : `data/${f}.b64.txt`, tick)));
  const unb64 = buf => { const s = atob(new TextDecoder().decode(buf).trim()), out = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i); return out.buffer; };
  const bufs = raw.map((b, i) => i === 0 ? b : unb64(b));
  const meta = JSON.parse(new TextDecoder().decode(bufs[0]));
  const hm = new Float32Array(bufs[1]);
  const heroB = new Uint8Array(bufs[2]), predB = new Uint8Array(bufs[3]), truthB = new Uint8Array(bufs[4]);
  const maskB = new Uint8Array(bufs[5]), litB = new Uint8Array(bufs[6]);
  const T = meta.txs, HERO = meta.hero, H = T[HERO];
  const heroLayer = k => heroB.subarray(k * NN, (k + 1) * NN);
  const predOf = i => predB.subarray(i * NN, (i + 1) * NN);
  const truthOf = i => truthB.subarray(i * NN, (i + 1) * NN);
  const dbOf = code => meta.encoding.db0 + meta.encoding.db_step * code;

  // ---------- terrain geometry: remove the best-fit plane and stretch heights (affine, so visibility is unchanged)
  let sz = 0, sc = 0, sr = 0, s2 = 0;
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const z = hm[r * N + c], dc = c - HALF, dr = r - HALF;
    sz += z; sc += dc * z; sr += dr * z; s2 += dc * dc;
  }
  const zm = sz / NN, pa = sc / s2, pb = sr / s2;
  const plane = (c, r) => zm + pa * (c - HALF) + pb * (r - HALF);
  let lo = 1e9, hi = -1e9;
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const d = hm[r * N + c] - plane(c, r); lo = Math.min(lo, d); hi = Math.max(hi, d);
  }
  const VZ = clamp(Math.round(2 * 46 / (hi - lo)) / 2, 1, 5);
  $('#vz').textContent = String(VZ);
  $('#modelnote').textContent = `The final blend from our competition entry. Our 82.4M-parameter U-Net and Asaf's 31.8M-parameter residual U-Net each correct a physics map, and each is averaged over 8 rotated and mirrored views. At 415 MHz the blend gives Asaf's network 81% of the weight and ours 19%. Both trained on the training split only, so neither saw this terrain. The entry we submitted also has a copy of our U-Net that trained on the validation split too. It is left out here so these errors stay fair.`;
  const Y = (z, c, r) => VZ * (z - plane(c, r));
  const dispH = new Float32Array(NN);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) dispH[r * N + c] = Y(hm[r * N + c], c, r);
  const bil = (A, r, c) => {
    r = clamp(r, 0, N - 1.001); c = clamp(c, 0, N - 1.001);
    const r0 = Math.floor(r), c0 = Math.floor(c), fr = r - r0, fc = c - c0, i = r0 * N + c0;
    return A[i] * (1 - fr) * (1 - fc) + A[i + N] * fr * (1 - fc) + A[i + 1] * (1 - fr) * fc + A[i + N + 1] * fr * fc;
  };
  const hgt = (r, c) => bil(hm, r, c);
  const dispAt = (x, z) => bil(dispH, z + HALF, x + HALF);
  const disp = (c, r, z) => [c - HALF, Y(z, c, r), r - HALF];

  // ---------- renderer, camera, bloom
  const canvas = $('#scene');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  renderer.setClearColor(0x07070b, 1);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.5, 4000);
  const controls = new THREE.OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, dampingFactor: 0.08, maxPolarAngle: 1.42, minDistance: 25, maxDistance: 650, autoRotateSpeed: 0.35 });
  const pr = renderer.getPixelRatio();
  const rt = renderer.capabilities.isWebGL2 && THREE.WebGLMultisampleRenderTarget
    ? new THREE.WebGLMultisampleRenderTarget(innerWidth * pr, innerHeight * pr, { format: THREE.RGBAFormat }) : undefined;
  const composer = new THREE.EffectComposer(renderer, rt);
  composer.addPass(new THREE.RenderPass(scene, camera));
  const bloom = new THREE.UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.8, 0.5, 0.7);
  composer.addPass(bloom);

  const dataTex = (w, h, data) => {
    const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
    t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
  };
  const rampData = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) { const c = rampAt(i / 255); rampData.set([...c, 255], i * 4); }
  const rampTex = dataTex(256, 1, rampData);
  const texA = dataTex(N, N, new Uint8Array(NN * 4)), texB = dataTex(N, N, new Uint8Array(NN * 4)), texC = dataTex(N, N, new Uint8Array(NN * 4));

  // ---------- per-map textures: R strength, G rim glow, B lit share, A sampled by the simulator
  const sLUT = new Uint8Array(256);
  for (let k = 0; k < 256; k++) sLUT[k] = Math.round(255 * clamp((112 - dbOf(k)) / 62, 0, 1));
  const litOf = i => {
    const out = new Float32Array(NN), o = i * (NN / 4);
    for (let p = 0; p < NN; p++) out[p] = ((litB[o + (p >> 2)] >> (6 - 2 * (p & 3))) & 3) / 3;
    return out;
  };
  const maskOf = i => {
    const out = new Uint8Array(NN), o = i * (NN / 8);
    for (let p = 0; p < NN; p++) out[p] = (maskB[o + (p >> 3)] >> (7 - (p & 7))) & 1;
    return out;
  };
  const litCache = new Map(), maskCache = new Map();
  const lit = i => { if (!litCache.has(i)) litCache.set(i, litOf(i)); return litCache.get(i); };
  const mask = i => { if (!maskCache.has(i)) maskCache.set(i, maskOf(i)); return maskCache.get(i); };
  function rgbaMap(codes, i, open) {
    const L = open ? null : lit(i), M = mask(i), tr = T[i].row, tc = T[i].col, out = new Uint8Array(NN * 4);
    const la = (r, c) => (r < 0 || c < 0 || r > N - 1 || c > N - 1) ? 1 : L[Math.round(r) * N + Math.round(c)];
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const p = r * N + c, l = L ? L[p] : 1;
      let crest = 0;
      if (L && l > 0) {
        const dr = r - tr, dc = c - tc, d = Math.hypot(dr, dc);
        if (d > 3) {
          const ur = dr / d, uc = dc / d;
          crest = clamp(l - Math.min(la(r + 2 * ur, c + 2 * uc), la(r + 4 * ur, c + 4 * uc)), 0, 1) * l;
        }
      }
      out[4 * p] = sLUT[codes[p]]; out[4 * p + 1] = 255 * crest; out[4 * p + 2] = 255 * l; out[4 * p + 3] = open ? 255 : 255 * M[p];
    }
    return out;
  }
  function rgbaSigned(i, valueAt) {         // aqua where value > 0 (signal stronger), magenta where < 0
    const out = new Uint8Array(NN * 4), M = mask(i);
    for (let p = 0; p < NN; p++) {
      const v = M[p] ? valueAt(p) : 0;
      out[4 * p] = v > 0 ? 255 : 0; out[4 * p + 1] = 255 * Math.min(Math.abs(v) / 8, 1); out[4 * p + 3] = 255;
    }
    return out;
  }
  const cache = new Map();
  const memo = (k, f) => { if (!cache.has(k)) cache.set(k, f()); return cache.get(k); };
  const MAPS = {
    free: () => memo('free', () => rgbaMap(heroLayer(0), HERO, true)),
    phys: () => memo('phys', () => rgbaMap(heroLayer(1), HERO)),
    pred: i => memo('pred' + i, () => rgbaMap(predOf(i), i)),
    sim: i => memo('sim' + i, () => rgbaMap(truthOf(i), i)),
    corr: () => memo('corr', () => rgbaSigned(HERO, p => (heroLayer(4)[p] - 128) * meta.encoding.corr_step)),
    err: i => memo('err' + i, () => { const P = predOf(i), S = truthOf(i); return rgbaSigned(i, p => (S[p] - P[p]) * meta.encoding.db_step); }),
    dark: () => memo('dark', () => { const o = new Uint8Array(NN * 4); for (let p = 0; p < NN; p++) o[4 * p + 3] = 255; return o; }),
  };

  // ---------- terrain mesh and shader
  const pos = new Float32Array(NN * 3), uv = new Float32Array(NN * 2), idx = new Uint32Array((N - 1) * (N - 1) * 6);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const i = r * N + c;
    pos.set([c - HALF, dispH[i], r - HALF], 3 * i); uv.set([(c + 0.5) / N, (r + 0.5) / N], 2 * i);
  }
  let q = 0;
  for (let r = 0; r < N - 1; r++) for (let c = 0; c < N - 1; c++) {
    const a = r * N + c, b = a + 1, cc = a + N, d = cc + 1;
    idx.set([a, cc, b, b, cc, d], q); q += 6;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeVertexNormals();
  const U = {
    uA: { value: texA }, uB: { value: texB }, uC: { value: texC }, uRamp: { value: rampTex },
    uMix: { value: 1 }, uRad: { value: 1e4 }, uSeep: { value: 1 }, uCAmt: { value: 0 }, uCLvl: { value: 1.05 },
    uEmit: { value: 1 }, uRim: { value: 1 }, uSig: { value: 0 }, uWipe: { value: -1 }, uTxL: { value: 1 },
    uTX: { value: new V3() }, uTXp: { value: new THREE.Vector2() }, uSun: { value: new V3(-0.55, 0.42, -0.72).normalize() },
  };
  const terrain = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    uniforms: U,
    vertexShader: `varying vec2 vUv; varying vec3 vPos; varying vec3 vN;
      void main(){ vUv = uv; vPos = position; vN = normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform sampler2D uA, uB, uC, uRamp;
      uniform float uMix, uRad, uSeep, uCAmt, uCLvl, uEmit, uRim, uSig, uWipe, uTxL;
      uniform vec3 uTX, uSun; uniform vec2 uTXp;
      varying vec2 vUv; varying vec3 vPos; varying vec3 vN;
      void main(){
        vec4 a = texture2D(uA, vUv), b = texture2D(uB, vUv);
        float d = distance(vUv * 256.0 - 0.5, uTXp);
        float f = uMix * (1.0 - smoothstep(uRad - 16.0, uRad, d));
        if (uWipe > -0.5) f = step(uWipe, vUv.x);
        float sb = mix(b.r * uSeep, b.r, b.b);
        float s = mix(a.r, sb, f), crest = mix(a.g, b.g, f), valid = mix(a.a, b.a, f);
        vec3 n = normalize(vN);
        float sun = max(dot(n, uSun), 0.0);
        vec3 L = uTX - vPos; float dl = length(L);
        float tl = max(dot(n, L / dl), 0.0) / (1.0 + dl * dl / 14000.0);
        float grey = 0.055 + 0.40 * sun + 0.34 * tl * uTxL;
        vec3 rc = texture2D(uRamp, vec2(clamp(0.15 + 0.85 * pow(s + 1e-4, 2.2), 0.004, 0.996), 0.5)).rgb;
        vec3 tint = mix(vec3(0.82), rc / max(max(rc.r, max(rc.g, rc.b)), 0.05), 0.62 * uSig);
        vec3 col = grey * tint;
        vec3 em = rc * pow(s + 1e-4, 3.0) * uEmit + vec3(1.0, 0.92, 0.8) * crest * (0.18 + 0.82 * s) * 0.85 * uRim;
        em *= uSig * mix(0.45, 1.0, valid);
        vec4 c = texture2D(uC, vUv);
        float show = uCAmt * (1.0 - smoothstep(uCLvl - 0.05, uCLvl, c.g));
        em *= 1.0 - 0.85 * uCAmt;
        col *= 1.0 - 0.45 * uCAmt;
        vec3 cc = c.r > 0.5 ? vec3(0.13, 0.92, 0.86) : vec3(1.0, 0.25, 0.66);
        em += cc * pow(c.g + 1e-4, 1.15) * 1.7 * show;
        col = 1.0 - (1.0 - col) * (1.0 - clamp(em, 0.0, 1.0));
        if (uWipe > -0.5) col += vec3(0.75, 0.9, 1.0) * exp(-abs(vUv.x - uWipe) * 256.0 / 1.2) * 0.9;
        gl_FragColor = vec4(col, 1.0);
      }`,
  }));
  scene.add(terrain);

  // ---------- stars
  {
    const n = 900, p = new Float32Array(n * 3), a = new Float32Array(n), rng = mulberry(7);
    for (let i = 0; i < n; i++) {
      const th = rng() * Math.PI * 2, ph = Math.acos(rng() * 0.92), R = 1800;
      p.set([R * Math.sin(ph) * Math.cos(th), R * Math.cos(ph) - 200, R * Math.sin(ph) * Math.sin(th)], 3 * i); a[i] = 0.15 + 0.6 * rng() ** 3;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('aA', new THREE.BufferAttribute(a, 1));
    scene.add(new THREE.Points(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      vertexShader: 'attribute float aA; varying float vA; void main(){ vA = aA; gl_PointSize = 1.6; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying float vA; void main(){ gl_FragColor = vec4(vec3(0.85, 0.85, 1.0), vA); }',
    })));
  }

  // ---------- transmitter: mast, glowing tip, pulse ring, markers for all 51 positions
  const RT = { value: 0 }, RS = { value: 800 };
  const glowMat = (color, size) => new THREE.ShaderMaterial({
    uniforms: { uScale: RS, uSize: { value: size }, uA: { value: 1 }, uCol: { value: new THREE.Color(color) } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `uniform float uScale, uSize; attribute float aA; varying float vA;
      void main(){ vA = aA; vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_PointSize = clamp(uSize * uScale / -mv.z, 2.0, 64.0); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uA; uniform vec3 uCol; varying float vA;
      void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(uCol, exp(-r * r * 5.0) * uA * vA); }`,
  });
  const pointsOf = (positions, alphas, mat) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions.flat()), 3));
    g.setAttribute('aA', new THREE.BufferAttribute(new Float32Array(alphas), 1));
    return new THREE.Points(g, mat);
  };
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 1, 10), new THREE.MeshBasicMaterial({ color: 0xd9d3e2 }));
  const tip = pointsOf([[0, 0, 0]], [1], glowMat('#fff3dc', 2.6));
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.85, 1, 96), new THREE.MeshBasicMaterial({ color: 0xffc98a, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2;
  scene.add(mast, tip, ring);
  const markerA = T.map(() => 0.75);
  const markers = pointsOf(T.map(t => disp(t.col, t.row, t.z + 1.2)), markerA, glowMat('#cfe6ff', 3.2));
  markers.material.uniforms.uA.value = 0;
  scene.add(markers);
  const tx = { c: H.col, r: H.row, z: H.z };
  let txI = HERO;
  function applyTX() {
    const [x, , z] = disp(tx.c, tx.r, 0), y0 = Y(hgt(tx.r, tx.c), tx.c, tx.r), yA = Y(tx.z, tx.c, tx.r);
    mast.position.set(x, (y0 + yA) / 2, z); mast.scale.y = Math.max(yA - y0, 0.5);
    tip.position.set(x, yA, z); ring.position.set(x, y0 + 0.4, z);
    U.uTX.value.set(x, yA + 7, z); U.uTXp.value.set(tx.c, tx.r);
  }
  function setMarkers() {
    const a = markers.geometry.attributes.aA;
    for (let i = 0; i < T.length; i++) a.array[i] = i === txI ? 0 : 0.75;
    a.needsUpdate = true;
  }

  // ---------- line of sight in the browser, from the antenna to a point 1 m above the ground
  function castRay(t, r1, c1) {
    const L = Math.hypot(r1 - t.row, c1 - t.col), n = Math.floor(L * 2) + 2, zt = hgt(r1, c1) + 1;
    const dist = [], ground = [], line = [];
    let stop = n - 1, blocked = false;
    for (let k = 0; k < n; k++) {
      const s = k / (n - 1), rr = t.row + (r1 - t.row) * s, cc = t.col + (c1 - t.col) * s, g = hgt(rr, cc), lz = t.z + (zt - t.z) * s;
      dist.push(L * s); ground.push(g); line.push(lz);
      if (!blocked && k > 0 && k < n - 1 && g > lz) { blocked = true; stop = k; }
    }
    let ob = 0;
    if (blocked) for (let k = stop; k < n - 1 && ground[k] > line[k]; k++) ob = Math.max(ob, ground[k] - line[k]);
    const s = stop / (n - 1);
    return {
      A: disp(t.col, t.row, t.z), B: disp(t.col + (c1 - t.col) * s, t.row + (r1 - t.row) * s, t.z + (zt - t.z) * s),
      len: Math.max(L * s, 0.5), total: L, blocked, stop, dist, ground, line, ob, start: 0,
    };
  }
  function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function fan(t, n, dmin, dmax, rng) {
    const out = [];
    for (let j = 0; j < n; j++) {
      const a = rng() * Math.PI * 2, d = dmin + rng() * (dmax - dmin);
      out.push(castRay(t, clamp(t.row + Math.sin(a) * d, 1, N - 2), clamp(t.col + Math.cos(a) * d, 1, N - 2)));
    }
    return out;
  }
  function pickOpening(t) {
    let best = null, score = -1e9, any = null;
    for (let a = 0; a < 360; a += 1.5) {
      const th = a * Math.PI / 180;
      let d = 115;
      while (d > 60 && !(t.row + Math.sin(th) * d > 2 && t.row + Math.sin(th) * d < N - 3 && t.col + Math.cos(th) * d > 2 && t.col + Math.cos(th) * d < N - 3)) d -= 5;
      if (d <= 60) continue;
      const ray = castRay(t, t.row + Math.sin(th) * d, t.col + Math.cos(th) * d);
      if (!ray.blocked) continue;
      if (!any || ray.ob > any.ob) any = ray;
      if (ray.len < 22 || ray.len > 65) continue;
      const sc = Math.min(ray.ob, 6) - 0.03 * Math.abs(ray.len - 40);
      if (sc > score) { score = sc; best = ray; }
    }
    return best || any;
  }

  // ---------- comet rays: thin cores that light up behind a moving head, with impact flashes
  const sets = [];
  function raySet(rays, { speed = 150, tail = 16, trail = 0.14, ember = 0.3, life = Infinity } = {}) {
    const K = 28, n = rays.length;
    const lp = new Float32Array(n * K * 6), lt = new Float32Array(n * K * 2), ls = new Float32Array(n * K * 2), ll = new Float32Array(n * K * 2);
    const hp = [], hb = [], hs = [], hl = [], ip = [], it = [];
    let v = 0, end = 0;
    rays.forEach(R => {
      for (let k = 0; k < K; k++) for (const s of [k / K, (k + 1) / K]) {
        lp.set(R.A.map((a, j) => a + (R.B[j] - a) * s), 3 * v); lt[v] = s; ls[v] = R.start; ll[v] = R.len; v++;
      }
      hp.push(R.A); hb.push(R.B); hs.push(R.start); hl.push(R.len);
      if (R.blocked) { ip.push(R.B); it.push(R.start + R.len / speed); }
      end = Math.max(end, R.start + R.len / speed);
    });
    const u = { uTime: RT, uScale: RS, uRamp: { value: rampTex }, uSpeed: { value: speed }, uTail: { value: tail }, uTrail: { value: trail }, uFade: { value: 1 }, uEmber: { value: ember } };
    const add = { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: u };
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.BufferAttribute(lp, 3)); lg.setAttribute('aT', new THREE.BufferAttribute(lt, 1));
    lg.setAttribute('aStart', new THREE.BufferAttribute(ls, 1)); lg.setAttribute('aLen', new THREE.BufferAttribute(ll, 1));
    const lines = new THREE.LineSegments(lg, new THREE.ShaderMaterial({ ...add,
      vertexShader: `attribute float aT, aStart, aLen; uniform float uTime, uSpeed, uTail, uTrail, uFade; varying float vA, vS;
        void main(){
          float behind = ((uTime - aStart) * uSpeed / aLen - aT) * aLen;
          vA = behind >= 0.0 ? max(exp(-behind / uTail), uTrail * (1.0 - 0.5 * aT)) * uFade : 0.0;
          vS = 1.0 - 0.72 * aT * min(aLen / 170.0, 1.0);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `uniform sampler2D uRamp; varying float vA, vS;
        void main(){ gl_FragColor = vec4(min(texture2D(uRamp, vec2(vS, 0.5)).rgb * 1.5, 1.0), vA); }`,
    }));
    const hg = new THREE.BufferGeometry();
    hg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(hp.flat()), 3)); hg.setAttribute('aB', new THREE.BufferAttribute(new Float32Array(hb.flat()), 3));
    hg.setAttribute('aStart', new THREE.BufferAttribute(new Float32Array(hs), 1)); hg.setAttribute('aLen', new THREE.BufferAttribute(new Float32Array(hl), 1));
    const heads = new THREE.Points(hg, new THREE.ShaderMaterial({ ...add,
      vertexShader: `attribute vec3 aB; attribute float aStart, aLen; uniform float uTime, uSpeed, uFade, uScale; varying float vA;
        void main(){
          float h = (uTime - aStart) * uSpeed / aLen;
          vA = (h > 0.0 && h < 1.0) ? uFade : 0.0;
          vec4 mv = modelViewMatrix * vec4(mix(position, aB, clamp(h, 0.0, 1.0)), 1.0);
          gl_PointSize = max(2.0, 3.2 * uScale / -mv.z); gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `varying float vA; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(1.0, 0.95, 0.86, exp(-r * r * 4.0) * vA); }`,
    }));
    const group = new THREE.Group();
    group.add(lines, heads);
    if (ip.length) {
      const ig = new THREE.BufferGeometry();
      ig.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ip.flat()), 3)); ig.setAttribute('aTime', new THREE.BufferAttribute(new Float32Array(it), 1));
      group.add(new THREE.Points(ig, new THREE.ShaderMaterial({ ...add,
        vertexShader: `attribute float aTime; uniform float uTime, uFade, uScale, uEmber; varying float vA, vF;
          void main(){
            float dt = uTime - aTime, fl = dt < 0.0 ? 0.0 : exp(-dt * 3.2);
            vF = fl; vA = dt < 0.0 ? 0.0 : max(fl, uEmber) * uFade;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_PointSize = max(2.0, (3.0 + 9.0 * fl) * uScale / -mv.z); gl_Position = projectionMatrix * mv;
          }`,
        fragmentShader: `varying float vA, vF;
          void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; vec3 c = mix(vec3(1.0, 0.55, 0.25), vec3(1.0, 0.97, 0.9), vF);
            gl_FragColor = vec4(c, exp(-r * r * 4.5) * vA); }`,
      })));
    }
    scene.add(group);
    const set = { group, u, end, dieAt: life === Infinity ? Infinity : end + life, removeAt: Infinity };
    sets.push(set);
    return set;
  }
  function killSet(set, fade = 0.9) {
    if (set.removeAt < Infinity) return;
    tw(set.u.uFade, 'value', 0, fade); set.removeAt = now + fade + 0.05;
  }
  const clearRays = (fade = 0.9) => sets.forEach(s => killSet(s, fade));

  // ---------- profile strip: the ground along one ray, the ray, and where it is cut
  let prof = null;
  function showProfile(ray, speed) { prof = { ray, speed }; $('#strip').classList.remove('hide'); }
  const hideProfile = () => $('#strip').classList.add('hide');
  function drawProfile() {
    const cv = $('#prof'), w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !prof) return;
    const dpr = devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext('2d'), R = prof.ray, n = R.dist.length;
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const pl = 16, pr2 = 16, pt = 52, pb = 26;
    const lo = Math.min(...R.ground) - 0.6, hi = Math.max(...R.ground, ...R.line) + 0.8;
    const X = d => pl + d / R.total * (w - pl - pr2), Yp = z => pt + (hi - z) / (hi - lo) * (h - pt - pb);
    const gr = g.createLinearGradient(0, pt, 0, h);
    gr.addColorStop(0, 'rgba(150,145,160,.55)'); gr.addColorStop(1, 'rgba(150,145,160,.05)');
    g.beginPath(); g.moveTo(X(0), h);
    for (let k = 0; k < n; k++) g.lineTo(X(R.dist[k]), Yp(R.ground[k]));
    g.lineTo(X(R.total), h); g.closePath(); g.fillStyle = gr; g.fill();
    g.beginPath();
    for (let k = 0; k < n; k++) g.lineTo(X(R.dist[k]), Yp(R.ground[k]));
    g.strokeStyle = 'rgba(220,215,230,.8)'; g.lineWidth = 1.2; g.stroke();
    g.strokeStyle = '#d9d3e2'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(X(0), Yp(R.ground[0])); g.lineTo(X(0), Yp(R.line[0])); g.stroke();
    const hd = Math.max(0, (now - R.start) * prof.speed), sd = R.dist[R.stop], reach = Math.min(hd, sd);
    const lineAt = d => R.line[0] + (R.line[n - 1] - R.line[0]) * d / R.total;
    if (R.blocked && hd > sd) {
      g.save(); g.setLineDash([3, 5]); g.globalAlpha = Math.min(1, (hd - sd) / 30) * 0.8;
      g.strokeStyle = '#8f6be0'; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(X(sd), Yp(lineAt(sd))); g.lineTo(X(R.total), Yp(R.line[n - 1])); g.stroke(); g.restore();
    }
    if (reach > 0) {
      const lg = g.createLinearGradient(X(0), 0, X(Math.max(reach, 1)), 0);
      lg.addColorStop(0, '#fff3dc'); lg.addColorStop(1, '#ff8b3d');
      g.save(); g.shadowColor = '#ff9a4a'; g.shadowBlur = 12; g.strokeStyle = lg; g.lineWidth = 2.4;
      g.beginPath(); g.moveTo(X(0), Yp(R.line[0])); g.lineTo(X(reach), Yp(lineAt(reach))); g.stroke(); g.restore();
    }
    g.beginPath(); g.arc(X(R.total), Yp(R.line[n - 1]), 4, 0, Math.PI * 2);
    const done = hd >= (R.blocked ? sd : R.total);
    if (done && !R.blocked) { g.fillStyle = '#ffd47e'; g.fill(); } else { g.strokeStyle = 'rgba(220,215,230,.7)'; g.lineWidth = 1.5; g.stroke(); }
    if (R.blocked && hd >= sd) {
      const k = Math.exp(-(hd - sd) / prof.speed * 2.5), x = X(sd), y = Yp(lineAt(sd)), rg = g.createRadialGradient(x, y, 0, x, y, 10 + 16 * k);
      rg.addColorStop(0, 'rgba(255,248,234,1)'); rg.addColorStop(0.35, `rgba(255,160,80,${0.5 + 0.5 * k})`); rg.addColorStop(1, 'rgba(255,120,60,0)');
      g.fillStyle = rg; g.beginPath(); g.arc(x, y, 10 + 16 * k, 0, Math.PI * 2); g.fill();
    }
    g.fillStyle = '#ece9f2'; g.font = '600 14px Inter, sans-serif';
    g.fillText(!done ? 'Testing the line of sight…' : R.blocked
      ? `Blocked ${Math.round(sd)} m out by a ${R.ob.toFixed(1)} m rise.`
      : `Clear line of sight over ${Math.round(R.total)} m.`, pl, 22);
    g.fillStyle = '#a49eb3'; g.font = '12px Inter, sans-serif';
    g.fillText(`Antenna ${(R.line[0] - R.ground[0]).toFixed(1)} m up, receiver 1 m up. Heights stretched.`, pl, 40);
    g.fillText('0 m', pl, h - 8);
    const tl = `${Math.round(R.total)} m`;
    g.fillText(tl, w - pr2 - g.measureText(tl).width, h - 8);
  }

  // ---------- clock, tweens, timers, camera moves
  let now = 0, last = performance.now(), token = 0;
  const tws = [], timers = [];
  function tw(o, k, to, dur, delay = 0) {
    for (let i = tws.length - 1; i >= 0; i--) if (tws[i].o === o && tws[i].k === k) tws.splice(i, 1);
    if (RM) { dur = 0.001; delay = 0; }
    tws.push({ o, k, to, dur: Math.max(dur, 0.001), t: -delay, from: null });
  }
  const later = (sec, fn) => timers.push({ t: now + (RM ? 0 : sec), fn, tok: token });
  let cam = null;
  function camTo(p, t, dur = 2.4) {
    const k = camera.aspect < 1 ? Math.min(2, 1.05 / camera.aspect) : 1;          // pull back on tall screens
    p = p.map((v, j) => t[j] + (v - t[j]) * k);
    if (RM || dur <= 0) { camera.position.set(...p); controls.target.set(...t); cam = null; return; }
    cam = { p0: camera.position.clone(), t0: controls.target.clone(), p1: new V3(...p), t1: new V3(...t), t: 0, dur };
    controls.enabled = false;
  }
  const VIEWS = {
    over: [[150, 170, 215], [0, -6, 8]],
    over2: [[-185, 160, 190], [0, -6, 8]],
    over3: [[40, 215, 250], [0, -6, 4]],
    top: [[0, 320, 150], [0, -8, 6]],
  };
  function sideView(R) {
    const A = new V3(...R.A), B = new V3(...R.B), mid = A.clone().lerp(B, 0.5), dir = B.clone().sub(A);
    dir.y = 0; dir.normalize();
    const opts = [1, -1].map(sg => {
      const p = mid.clone().addScaledVector(new V3(-dir.z, 0, dir.x), 85 * sg).addScaledVector(dir, -10);
      p.y = Math.max(mid.y, dispAt(p.x, p.z)) + 24;
      return p;
    }).sort((a, b) => dispAt(a.x, a.z) - dispAt(b.x, b.z));
    return [[opts[0].x, opts[0].y, opts[0].z], [mid.x, mid.y - 2, mid.z]];
  }

  // ---------- what is on the ground
  let cur = null;                                   // the RGBA map now shown
  const V = { mode: 'map', codes: null, label: '', codesB: null, labelB: '', i: HERO };
  function setMap(rgba, dur = 1.2) {
    texA.image.data.set(cur || rgba); texB.image.data.set(rgba); texA.needsUpdate = texB.needsUpdate = true;
    U.uRad.value = 1e4; U.uSeep.value = 1; U.uMix.value = 0; tw(U.uMix, 'value', 1, dur); cur = rgba;
  }
  function reveal(from, rgba, dur = 3.2, seep = null) {
    texA.image.data.set(from); texB.image.data.set(rgba); texA.needsUpdate = texB.needsUpdate = true;
    U.uMix.value = 1; U.uRad.value = 0; tw(U.uRad, 'value', 420, dur);
    if (seep) { U.uSeep.value = 0; tw(U.uSeep, 'value', 1, seep[1], seep[0]); } else U.uSeep.value = 1;
    cur = rgba;
  }
  const setC = rgba => { texC.image.data.set(rgba); texC.needsUpdate = true; };
  function legend(kind) {
    $('#legend').classList.toggle('hide', kind === 'none');
    $('#legMap').hidden = kind !== 'map';
    $('#legCorr').hidden = kind !== 'corr' && kind !== 'err';
    if (kind === 'corr') { $('#legCorrTitle').textContent = "The networks' change to our physics"; $('#legA').textContent = 'Signal made stronger'; $('#legM').textContent = 'Signal made weaker'; }
    if (kind === 'err') { $('#legCorrTitle').textContent = 'Model compared with the simulation'; $('#legA').textContent = 'Model says stronger'; $('#legM').textContent = 'Model says weaker'; }
  }

  // ---------- panel helpers
  const f1 = x => x.toFixed(1), f2 = x => x.toFixed(2);
  function stats(rows, active) {
    const max = Math.max(...rows.map(r => r[1]));
    $('#stats').replaceChildren(...rows.map(([label, val, on], i) => {
      const d = document.createElement('div');
      d.className = 'bar' + (i === active ? ' now' : '') + (on ? '' : ' off');
      const s = document.createElement('span'), bar = document.createElement('span'), iEl = document.createElement('i'), b = document.createElement('b');
      s.textContent = label; iEl.style.width = on ? `${(val / max * 100).toFixed(1)}%` : '0%'; bar.append(iEl);
      b.textContent = on ? `${f2(val)} dB` : ''; d.append(s, bar, b); return d;
    }));
  }
  const heroStats = (unlocked, active) => stats([['Free space', H.rmse_free_space, unlocked > 0], ['Physics', H.rmse_physics, unlocked > 1], ['Physics + networks', H.rmse_model, unlocked > 2]], active);
  function tools(list) {
    $('#tools').replaceChildren(...list.map(t => {
      const b = document.createElement('button');
      b.textContent = t.label; if (t.id) b.id = t.id; if (t.on) b.classList.add('on');
      b.addEventListener('click', () => t.fn(b)); return b;
    }));
  }
  const read = s => { $('#read').textContent = s; };

  // ---------- chapter 3: moving the transmitter
  const order = [HERO];
  { const left = new Set(T.keys()); left.delete(HERO);
    while (left.size) {
      const a = T[order[order.length - 1]];
      let best = -1, bd = 1e9;
      for (const j of left) { const d = Math.hypot(T[j].row - a.row, T[j].col - a.col); if (d < bd) { bd = d; best = j; } }
      order.push(best); left.delete(best);
    } }
  let view = 'pred', walking = false, nextMove = 0, wipeV = 0.5;
  function pulse() {
    ring.material.opacity = 0.9; ring.scale.setScalar(2);
    tw(ring.material, 'opacity', 0, 1.6); tw(ring.scale, 'x', 70, 1.6); tw(ring.scale, 'y', 70, 1.6); tw(ring.scale, 'z', 70, 1.6);
  }
  function showView(i, dur = 1.0) {
    U.uWipe.value = -1; $('#wipe').classList.add('hide');
    if (view !== 'err') tw(U.uCAmt, 'value', 0, 0.6);
    if (view === 'pred' || view === 'err') { setMap(MAPS.pred(i), dur); Object.assign(V, { mode: 'map', codes: predOf(i), label: 'Model', i }); }
    if (view === 'sim') { setMap(MAPS.sim(i), dur); Object.assign(V, { mode: 'map', codes: truthOf(i), label: 'Simulation', i }); }
    if (view === 'wipe') {
      texA.image.data.set(MAPS.pred(i)); texB.image.data.set(MAPS.sim(i)); texA.needsUpdate = texB.needsUpdate = true; cur = MAPS.pred(i);
      U.uWipe.value = wipeV; $('#wipe').classList.remove('hide');
      Object.assign(V, { mode: 'wipe', codes: predOf(i), label: 'Model', codesB: truthOf(i), labelB: 'Simulation', i });
    }
    if (view === 'err') { setC(MAPS.err(i)); U.uCLvl.value = 1.05; tw(U.uCAmt, 'value', 1, 0.8); V.mode = 'err'; }
    legend(view === 'err' ? 'err' : 'map');
  }
  function moveTo(i, dur = 1.0, burst = true) {
    txI = i; setMarkers();
    const t = T[i];
    tw(tx, 'c', t.col, dur); tw(tx, 'r', t.row, dur); tw(tx, 'z', t.z, dur);
    showView(i, dur);
    if (burst) later(dur * 0.9, () => {
      const rng = mulberry(1000 + i), rs = fan(t, 26, 25, 95, rng);
      rs.forEach(R => { R.start = now + rng() * 0.25; });
      raySet(rs, { speed: 170, tail: 14, trail: 0, ember: 0.12, life: 1.2 }); pulse();
    });
    posRead();
  }
  function posRead() {
    const k = order.indexOf(txI) + 1, t = T[txI];
    read(step === 7 ? `Position ${k} of 51. Model error on this map: ${f2(t.rmse_model)} dB.` : `Model error on this map: ${f2(t.rmse_model)} dB.`);
  }
  const stepPos = d => moveTo(order[(order.indexOf(txI) + d + order.length) % order.length], 0.9);

  // ---------- the story
  const opening = pickOpening(H);
  const CH = ['Chapter 1 of 3 · Line of sight', 'Chapter 2 of 3 · Physics, then two networks', 'Chapter 3 of 3 · The walk'];
  let volley = null, step = -1, clickMode = 'none';
  function fireVolleys() {
    const rng = mulberry(11), rays = [];
    for (let v = 0; v < 4; v++) fan(H, 40, 40, 175, rng).forEach(R => { R.start = now + v * 1.1 + rng() * 0.5; rays.push(R); });
    volley = raySet(rays, { speed: 150, tail: 16, trail: 0.16, ember: 0.32 });
    return rays.filter(R => R.blocked).length;
  }
  function fireOpening(delay = 0.3) {
    opening.start = now + delay;
    raySet([opening], { speed: 22, tail: 26, trail: 0.5, ember: 0.5 });
    showProfile(opening, 22);
  }
  const blockedCount = (() => { const rng = mulberry(11); let n = 0; for (let v = 0; v < 4; v++) n += fan(H, 40, 40, 175, rng).filter(R => R.blocked).length; return n; })();
  const toHero = dur => { if (txI !== HERO) { txI = HERO; tw(tx, 'c', H.col, dur); tw(tx, 'r', H.row, dur); tw(tx, 'z', H.z, dur); } };

  const STEPS = [
    { ch: 0, title: 'Radio travels in straight lines',
      body: [`A transmitter on a ${f1(H.z - hgt(H.row, H.col))} m mast sends a ray toward a receiver 1 m above the ground.`,
        'The simulator behind this dataset leaves out diffraction, so radio does not bend over ridges. When the ground rises into the path, the receiver sits in radio shadow.'],
      enter(prev) {
        clearRays(); toHero(1); tw(U.uSig, 'value', 0, 0.8); legend('none');
        camTo(...sideView(opening), prev < 0 ? 3.6 : 2.4);
        later(prev < 0 ? 3.4 : 2.2, () => fireOpening());
        tools([{ label: 'Replay ray', fn: () => { clearRays(0.4); fireOpening(0.5); } }]);
      } },
    { ch: 0, title: 'Every ridge casts a radio shadow',
      body: ['Four volleys of rays fan out from the transmitter. Each one is a real line-of-sight test against this patch of terrain.',
        `${blockedCount} of 160 are blocked. Each glow marks a spot where the terrain cuts a path.`],
      enter() {
        clearRays(); toHero(1); tw(U.uSig, 'value', 0, 0.8); legend('none'); hideProfile();
        camTo(...VIEWS.over, 2.6);
        later(1.3, fireVolleys);
        tools([{ label: 'Fire again', fn: () => { clearRays(0.4); later(0.5, fireVolleys); } }]);
      } },
    { ch: 0, title: "The simulator's radio map",
      body: ["This is the organizers' simulation for this transmitter: 4 billion rays with up to 100 bounces, giving the path loss at every square metre.",
        'Brighter means a stronger signal. Shadows are dim, not black, because some signal still scatters in.'],
      note: 'Click the ground to fire a ray anywhere. Hover to read the path loss.',
      enter(prev) {
        if (prev === 1 && volley) killSet(volley, 3.0); else clearRays();
        toHero(1); hideProfile(); legend('map'); clickMode = 'fire';
        if (prev !== 1) camTo(...VIEWS.over, 2.0);
        tw(U.uSig, 'value', 1, 0.6); tw(U.uCAmt, 'value', 0, 0.5);
        reveal(MAPS.dark(), MAPS.sim(HERO), 3.4, [2.0, 2.6]);
        Object.assign(V, { mode: 'map', codes: truthOf(HERO), label: 'Simulation' });
        tools([{ label: 'Replay', fn: () => reveal(MAPS.dark(), MAPS.sim(HERO), 3.4, [2.0, 2.6]) }]);
      } },
    { ch: 1, title: 'Free space: terrain ignored',
      body: ['The simplest model uses distance alone. It glows evenly outward and shines straight through the hills.',
        'The faint outlines are the real shadows it misses.'],
      enter() {
        clearRays(); toHero(1); hideProfile(); legend('map'); clickMode = 'fire';
        tw(U.uSig, 'value', 1, 0.6); tw(U.uCAmt, 'value', 0, 0.5);
        camTo(...VIEWS.over2, 2.4);
        setMap(MAPS.free(), 1.4);
        later(1.5, () => { texA.image.data.set(MAPS.phys()); texA.needsUpdate = true; U.uMix.value = 1; tw(U.uMix, 'value', 0.86, 1.6); });
        Object.assign(V, { mode: 'map', codes: heroLayer(0), label: 'Free space' });
        heroStats(1, 0); tools([]);
      } },
    { ch: 1, title: 'Our physics',
      body: ['Our physics code tests the line of sight from the transmitter to every pixel. Shadows carve in wherever it is cut.',
        'Then it adds signal that scatters off the ground once or twice, reflects off it, or passes through it. The shadows fill with faint light.'],
      enter() {
        clearRays(); toHero(1); hideProfile(); legend('map'); clickMode = 'fire';
        tw(U.uSig, 'value', 1, 0.6); tw(U.uCAmt, 'value', 0, 0.5);
        camTo(...VIEWS.over2, 2.0);
        const run = () => { heroStats(1, 0); reveal(MAPS.free(), MAPS.phys(), 3.2, [3.1, 2.4]); later(3.1, () => heroStats(2, 1)); };
        run();
        Object.assign(V, { mode: 'map', codes: heroLayer(1), label: 'Physics' });
        tools([{ label: 'Replay', fn: run }]);
      } },
    { ch: 1, title: "The networks' correction",
      body: ["Two U-Nets, ours and Asaf's, look at the terrain and the physics. Their blend adjusts our physics map pixel by pixel.",
        `Small changes appear first, then the big ones, up to ${Math.round(meta.max_abs_correction_db)} dB on this map.`],
      note: 'Hover to read the change at any spot.',
      enter() {
        clearRays(); toHero(1); hideProfile(); legend('corr'); clickMode = 'none';
        tw(U.uSig, 'value', 1, 0.6);
        camTo(...VIEWS.top, 2.2);
        if (cur !== MAPS.phys()) setMap(MAPS.phys(), 1.0);
        setC(MAPS.corr());
        const run = () => { U.uCLvl.value = 0; tw(U.uCAmt, 'value', 1, 0.8); tw(U.uCLvl, 'value', 1.05, 5.0, 0.4); };
        run();
        V.mode = 'corr'; heroStats(2, 1);
        tools([{ label: 'Replay', fn: run }]);
      } },
    { ch: 1, title: 'Physics plus networks',
      body: [`Folding the correction in brings the error on this map down to ${f2(H.rmse_model)} dB.`,
        `Over all 51 transmitter positions on this terrain: free space ${f1(meta.terrain_rmse.free_space)} dB, physics ${f2(meta.terrain_rmse.physics)} dB, physics plus networks ${f2(meta.terrain_rmse.model)} dB.`],
      note: `That is one terrain. On all ${meta.val_maps.toLocaleString('en-US')} validation maps at 415 MHz, the blend averages ${f2(meta.val_rmse_model['415'])} dB.`,
      enter() {
        clearRays(); toHero(1); hideProfile(); legend('map'); clickMode = 'fire';
        tw(U.uSig, 'value', 1, 0.6); tw(U.uCAmt, 'value', 0, 1.6);
        camTo(...VIEWS.over2, 2.2);
        setMap(MAPS.pred(HERO), 1.6);
        Object.assign(V, { mode: 'map', codes: predOf(HERO), label: 'Model' });
        heroStats(2, 1); later(0.9, () => heroStats(3, 2)); tools([]);
      } },
    { ch: 2, title: '51 transmitter positions',
      body: ['The organizers simulated 51 transmitter spots on this terrain. As the transmitter moves, the shadows swing around the ridges.',
        'Every map here is the final blend\'s prediction, on a terrain neither network saw in training.'],
      enter() {
        clearRays(); hideProfile(); clickMode = 'move';
        tw(U.uSig, 'value', 1, 0.6); view = 'pred';
        camTo(...VIEWS.over3, 2.2); later(2.3, () => { controls.autoRotate = !RM; });
        showView(txI, 1.0); posRead();
        walking = true; nextMove = now + 2.6;
        const pb = { label: 'Pause', fn: b => { walking = !walking; b.textContent = walking ? 'Pause' : 'Play'; nextMove = now + 0.3; } };
        tools([pb]);
      } },
    { ch: 2, title: 'Model or simulation?',
      body: ['Left of the seam is our model. Right of it is the simulation, built from 4 billion rays.',
        'Drag the seam and look for where they disagree.'],
      enter() {
        clearRays(); hideProfile(); clickMode = 'move';
        tw(U.uSig, 'value', 1, 0.6); view = 'wipe';
        camTo(...VIEWS.top, 2.2);
        wipeV = 0.04; showView(txI); const wp = { v: 0.04 };
        tw(wp, 'v', 0.5, 2.0, 0.8);
        const track = () => { if (view !== 'wipe' || wp.v >= 0.5) return; wipeV = U.uWipe.value = wp.v; $('#wipeIn').value = String(Math.round(wp.v * 1000)); requestAnimationFrame(track); };
        later(0.8, track); later(2.9, () => { wipeV = U.uWipe.value = 0.5; $('#wipeIn').value = '500'; });
        posRead();
        tools([{ label: 'Previous position', fn: () => stepPos(-1) }, { label: 'Next position', fn: () => stepPos(1) }]);
      } },
    { ch: 2, title: 'Where the model is wrong',
      body: ['Aqua: the model says the signal is stronger than the simulation does. Magenta: weaker. Dark ground is close to right.',
        'Brighter colour means a bigger miss, up to 8 dB and more.'],
      note: 'Hover to read the miss at any spot.',
      enter() {
        clearRays(); hideProfile(); clickMode = 'move';
        tw(U.uSig, 'value', 1, 0.6); view = 'err';
        camTo(...VIEWS.top, 2.0); showView(txI); posRead();
        tools([{ label: 'Previous position', fn: () => stepPos(-1) }, { label: 'Next position', fn: () => stepPos(1) }]);
      } },
    { ch: 2, title: 'Explore',
      body: ['Drag to orbit, scroll or pinch to zoom.', 'Click a marker to move the transmitter. Click the ground anywhere else to fire a ray.'],
      enter() {
        clearRays(); hideProfile(); clickMode = 'move';
        tw(U.uSig, 'value', 1, 0.6); camTo(...VIEWS.over3, 2.0);
        if (view !== 'pred' && view !== 'sim' && view !== 'wipe' && view !== 'err') view = 'pred';
        const names = [['pred', 'Model'], ['sim', 'Simulation'], ['wipe', 'Seam'], ['err', 'Error']];
        const vb = names.map(([k, label]) => ({ label, on: view === k, fn: b => { view = k; showView(txI, 0.8); [...$('#tools').children].forEach(x => x.classList.toggle('on', x === b)); } }));
        tools([...vb, { label: 'Play walk', fn: b => { walking = !walking; b.textContent = walking ? 'Pause walk' : 'Play walk'; nextMove = now + 0.3; b.classList.remove('on'); } }]);
        [...$('#tools').children].slice(0, 4).forEach((b, k) => b.classList.toggle('on', names[k][0] === view));
        showView(txI, 0.8); posRead();
      } },
  ];

  const dots = $('#dots');
  STEPS.forEach((s, i) => { const d = document.createElement('span'); if (i && STEPS[i - 1].ch !== s.ch) d.className = 'gap'; dots.append(d); });
  function go(k) {
    k = clamp(k, 0, STEPS.length - 1);
    const prev = step;
    step = k; token++;
    walking = false; controls.autoRotate = false;
    U.uWipe.value = -1; $('#wipe').classList.add('hide');
    $('#stats').replaceChildren(); read('');
    markers.material.uniforms.uA.value = STEPS[k].ch === 2 ? 1 : 0;
    const S = STEPS[k];
    $('#chap').textContent = CH[S.ch]; $('#title').textContent = S.title;
    $('#body').replaceChildren(...S.body.map(t => { const p = document.createElement('p'); p.textContent = t; return p; }),
      ...(S.note ? [Object.assign(document.createElement('p'), { id: 'note', textContent: S.note })] : []));
    [...dots.children].forEach((d, i) => d.classList.toggle('now', i === k));
    $('#back').disabled = k === 0;
    $('#next').textContent = k === STEPS.length - 1 ? 'Start over' : 'Next';
    S.enter(prev);
  }
  $('#next').addEventListener('click', () => go(step === STEPS.length - 1 ? 0 : step + 1));
  $('#back').addEventListener('click', () => go(step - 1));
  addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('input, summary')) return;
    if (e.key === 'ArrowRight') go(step + 1);
    if (e.key === 'ArrowLeft') go(step - 1);
  });
  $('#wipeIn').addEventListener('input', e => { wipeV = U.uWipe.value = Number(e.target.value) / 1000; });

  // ---------- picking the ground under the pointer, hover readout and clicks
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function pick(x, y) {
    const r = canvas.getBoundingClientRect();
    ndc.set((x - r.left) / r.width * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const o = ray.ray.origin, d = ray.ray.direction, p = new V3();
    let prevT = 0;
    for (let t = 0; t < 2400; t += 1) {
      p.copy(o).addScaledVector(d, t);
      if (Math.abs(p.x) > HALF || Math.abs(p.z) > HALF) { prevT = t; continue; }
      if (p.y < dispAt(p.x, p.z)) {
        let a = prevT, b = t;
        for (let k = 0; k < 10; k++) { const m = (a + b) / 2; p.copy(o).addScaledVector(d, m); if (p.y < dispAt(p.x, p.z)) b = m; else a = m; }
        return { c: p.x + HALF, r: p.z + HALF };
      }
      prevT = t;
    }
    return null;
  }
  const tip$ = $('#tip');
  let hover = null, down = null;
  canvas.addEventListener('pointermove', e => { hover = { x: e.clientX, y: e.clientY }; });
  canvas.addEventListener('pointerleave', () => { hover = null; tip$.style.display = 'none'; });
  canvas.addEventListener('pointerdown', e => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6 || performance.now() - down.t > 600) return;
    const g = pick(e.clientX, e.clientY);
    if (!g || clickMode === 'none') return;
    if (clickMode === 'move') {
      let best = -1, bd = 9;
      T.forEach((t, i) => { const d = Math.hypot(t.row - g.r, t.col - g.c); if (d < bd) { bd = d; best = i; } });
      if (best >= 0 && best !== txI) { moveTo(best, 0.9); return; }
    }
    const t = T[txI], R = castRay(t, clamp(g.r, 0.5, N - 1.5), clamp(g.c, 0.5, N - 1.5));
    if (R.total < 3) return;
    R.start = now + 0.05;
    raySet([R], { speed: 90, tail: 22, trail: 0.4, ember: 0.45, life: 5 });
    showProfile(R, 90);
  });
  function hoverRead() {
    if (!hover) return;
    const g = pick(hover.x, hover.y);
    if (!g) { tip$.style.display = 'none'; return; }
    const p = Math.round(clamp(g.r, 0, N - 1)) * N + Math.round(clamp(g.c, 0, N - 1));
    let s = '';
    if (V.mode === 'corr') {
      const v = (heroLayer(4)[p] - 128) * meta.encoding.corr_step;
      s = Math.abs(v) < 0.1 ? 'The networks left the physics as it was' : `The networks made the signal ${f1(Math.abs(v))} dB ${v > 0 ? 'stronger' : 'weaker'}`;
    } else if (V.mode === 'err') {
      if (!mask(V.i)[p]) s = 'Not sampled by the simulator';
      else {
        const v = (truthOf(V.i)[p] - predOf(V.i)[p]) * meta.encoding.db_step;
        s = Math.abs(v) < 0.25 ? 'Model matches the simulation here' : `Model says ${f1(Math.abs(v))} dB ${v > 0 ? 'stronger' : 'weaker'} than the simulation`;
      }
    } else if (V.codes) {
      const B = V.mode === 'wipe' && (g.c + 0.5) / N >= U.uWipe.value;
      s = `${B ? V.labelB : V.label}: ${f1(dbOf((B ? V.codesB : V.codes)[p]))} dB path loss`;
    }
    if (!s || U.uSig.value < 0.5) { tip$.style.display = 'none'; return; }
    tip$.textContent = s; tip$.style.display = 'block'; tip$.style.left = hover.x + 'px'; tip$.style.top = hover.y + 'px';
  }

  // ---------- frame loop
  function resize() {
    const w = innerWidth, h = innerHeight;
    renderer.setSize(w, h, false); composer.setSize(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    RS.value = h * renderer.getPixelRatio() / (2 * Math.tan(camera.fov * Math.PI / 360));
  }
  addEventListener('resize', resize);
  resize();
  let hoverTick = 0;
  function frame(ms) {
    const dt = Math.min(0.05, (ms - last) / 1000);
    last = ms;
    tickFrame(dt);
    requestAnimationFrame(frame);
  }
  function tickFrame(dt) {
    now += dt; RT.value = now;
    for (let i = tws.length - 1; i >= 0; i--) {
      const w = tws[i];
      w.t += dt;
      if (w.t < 0) continue;
      if (w.from === null) w.from = w.o[w.k];
      const p = Math.min(w.t / w.dur, 1);
      w.o[w.k] = w.from + (w.to - w.from) * eio(p);
      if (p >= 1) tws.splice(i, 1);
    }
    for (let i = timers.length - 1; i >= 0; i--) {
      const t = timers[i];
      if (t.tok !== token) { timers.splice(i, 1); continue; }
      if (now >= t.t) { timers.splice(i, 1); t.fn(); }
    }
    if (cam) {
      cam.t += dt;
      const p = eio(Math.min(cam.t / cam.dur, 1));
      camera.position.lerpVectors(cam.p0, cam.p1, p); controls.target.lerpVectors(cam.t0, cam.t1, p);
      if (cam.t >= cam.dur) { cam = null; controls.enabled = true; }
    }
    if (walking && now >= nextMove) { nextMove = now + 2.8; stepPos(1); }
    for (let i = sets.length - 1; i >= 0; i--) {
      const s = sets[i];
      if (now >= s.dieAt) killSet(s);
      if (now >= s.removeAt) { scene.remove(s.group); s.group.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); sets.splice(i, 1); }
    }
    applyTX();
    controls.update();
    composer.render();
    if (!$('#strip').classList.contains('hide')) drawProfile();
    if (hover && ++hoverTick % 3 === 0) hoverRead();
  }

  // first frame: far overview, ground unlit, then the story starts
  applyTX(); setMarkers();
  texA.image.data.set(MAPS.sim(HERO)); texB.image.data.set(MAPS.sim(HERO)); texA.needsUpdate = texB.needsUpdate = true; cur = MAPS.sim(HERO);
  camera.position.set(220, 300, 320); controls.target.set(0, -6, 8);
  $('#load').classList.add('done');
  go(0);
  requestAnimationFrame(t => { last = t; frame(t); });
  // for testing in a background tab, where the browser pauses animation frames
  window.__viz = { go, get step() { return step; }, opening, blockedCount, VZ, now: () => now,
    advance(sec) { for (let t = 0; t < sec; t += 1 / 30) tickFrame(1 / 30); } };
}

main().catch(e => { $('#loadTxt').textContent = `Could not start: ${e.message}`; console.error(e); });
}
