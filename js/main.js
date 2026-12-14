// 에피사이클 초상 3D — 원 N 개가 서로의 끝에 붙어 돌며 선화 한 장을 그린다.
// 원 사슬은 그림판 앞쪽으로 탑처럼 솟아 있고(큰 원이 위), 마지막 원의 끝(펜)이 그림판에 닿는다.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { fft } from './fft.js';
import { Spectrum } from './spectrum.js';

const $ = (id) => document.getElementById(id);
const S = 10;                 // 그림 좌표 [-1,1] → 세계 좌표 [-10,10]
const Q = new URLSearchParams(location.search);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- 데이터 ---------- */
const data = await (await fetch('data/portrait.json')).json();
const M = data.M, KALL = data.c.length;
const KF = new Float64Array(KALL), CR = new Float64Array(KALL), CI = new Float64Array(KALL), RAD = new Float64Array(KALL);
data.c.forEach(([k, re, im], i) => { KF[i] = k; CR[i] = re; CI[i] = im; RAD[i] = Math.hypot(re, im); });
const PEN = new Uint8Array(M);
{ let p = 0, v = data.penStart ? 1 : 0; for (const r of data.penRuns) { PEN.fill(v, p, p + r); p += r; v ^= 1; } }

const st = {
  N: Math.min(KALL, +(Q.get('N') || KALL)), t: +(Q.get('t') || 0), speed: 1, playing: !Q.has('pause'),
  tower: Q.has('flat') ? 0 : 1, towerNow: Q.has('flat') ? 0 : 1, autoCam: !Q.has('free'), circles: true, arms: true,
  loop: true, done: false, doneAt: 0, sound: false, quality: Q.get('q') || 'auto', shotLock: Q.get('shot'),
};
const DURATION = 110;         // 1× 에서 한 장을 다 그리는 시간(초)
const DEPTH = 9;              // 원 탑의 높이 (그림판에서 앞으로)

/* ---------- 렌더러·장면 ---------- */
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 4000);
camera.position.set(0, 0, 60);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.08; controls.target.set(0, 0, 2);
controls.addEventListener('start', () => setAutoCam(false));
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.85, 0.55, 0.12);
composer.addPass(bloom);
composer.addPass(new OutputPass());
const lineMats = [];
function pixelRatio(w) {
  const dpr = window.devicePixelRatio || 1;
  if (st.quality === '4k') return Math.min(3, Math.max(dpr, 3840 / Math.max(1, w)));
  if (st.quality === 'low') return 1;
  return Math.min(2, Math.max(dpr, 1.25));
}
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
  const pr = pixelRatio(w);
  renderer.setPixelRatio(pr); renderer.setSize(w, h, false);
  composer.setPixelRatio(pr); composer.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  lineMats.forEach((m) => m.resolution.set(w * pr, h * pr));
}
new ResizeObserver(resize).observe(canvas);

/* 하늘: 깊은 남색 → 보라, 옅은 성운과 별 */
const sky = new THREE.Mesh(new THREE.SphereGeometry(1500, 48, 24), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, uniforms: { uT: { value: 0 } },
  vertexShader: 'varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); gl_Position.z = gl_Position.w; }',
  fragmentShader: `varying vec3 vD; uniform float uT;
    float h(vec3 p){ p = fract(p*0.3183099+0.1); p *= 17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
    float n3(vec3 x){ vec3 i = floor(x), f = fract(x); f = f*f*(3.0-2.0*f);
      return mix(mix(mix(h(i),h(i+vec3(1,0,0)),f.x),mix(h(i+vec3(0,1,0)),h(i+vec3(1,1,0)),f.x),f.y),mix(mix(h(i+vec3(0,0,1)),h(i+vec3(1,0,1)),f.x),mix(h(i+vec3(0,1,1)),h(i+vec3(1,1,1)),f.x),f.y),f.z); }
    float fbm(vec3 p){ float s=0.0,a=0.5; for(int i=0;i<5;i++){ s+=a*n3(p); p*=2.02; a*=0.5; } return s; }
    void main(){
      vec3 d = normalize(vD);
      vec3 col = mix(vec3(0.012,0.016,0.045), vec3(0.05,0.03,0.09), smoothstep(-0.4, 0.8, d.y));
      float neb = fbm(d*2.2 + vec3(0.0, 0.0, uT*0.004));
      col += mix(vec3(0.05,0.10,0.24), vec3(0.24,0.07,0.22), fbm(d*3.1+5.0)) * pow(neb, 3.2) * 0.9;
      float s1 = h(floor(d*420.0)); col += vec3(0.85,0.9,1.0) * step(0.9975, s1) * (0.5 + 0.5*fract(s1*733.0));
      gl_FragColor = vec4(col, 1.0);
    }`,
}));
sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);

/* 바닥 격자 (그림판 아래) */
const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  vertexShader: 'varying vec3 vW; void main(){ vec4 w = modelMatrix*vec4(position,1.0); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }',
  fragmentShader: `varying vec3 vW;
    void main(){ vec2 g = abs(fract(vW.xz/2.0 - 0.5) - 0.5) / fwidth(vW.xz/2.0); float l = 1.0 - min(min(g.x, g.y), 1.0);
      float f = exp(-length(vW.xz - vec2(0.0, 6.0)) * 0.03);
      gl_FragColor = vec4(vec3(0.35,0.42,1.0), l * f * 0.45); }`,
}));
floor.position.y = -12.5; scene.add(floor);

/* 그림판: 얇은 검은 유리판 + 테두리 빛 */
const board = new THREE.Mesh(new THREE.PlaneGeometry(21.5, 21.5), new THREE.MeshBasicMaterial({ color: 0x070a1c, transparent: true, opacity: 0.95 }));
board.position.z = -0.06; scene.add(board);
const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(21.5, 21.5)), new THREE.LineBasicMaterial({ color: 0x5d6bd8, transparent: true, opacity: 0.55 }));
frame.position.z = -0.05; scene.add(frame);

/* ---------- 그린 선 (펜 자취) ---------- */
let trail = null, trailPrefix = null, trailXY = null;
const trailMat = new LineMaterial({ linewidth: 2.0, vertexColors: true, transparent: true, worldUnits: false });
lineMats.push(trailMat);
function buildTrail() {
  const re = new Float64Array(M), im = new Float64Array(M);
  for (let n = 0; n < st.N; n++) { const b = ((KF[n] % M) + M) % M; re[b] += CR[n]; im[b] += CI[n]; }
  fft(re, im, +1);
  trailXY = { re, im };
  let cnt = 0; for (let j = 0; j < M; j++) if (PEN[j] && PEN[(j + 1) % M]) cnt++;
  const pos = new Float32Array(cnt * 6), col = new Float32Array(cnt * 6);
  trailPrefix = new Int32Array(M + 1);
  const c0 = new THREE.Color(), cA = new THREE.Color(0xffe2a8), cB = new THREE.Color(0xffffff), cC = new THREE.Color(0x9fd0ff);
  let s = 0;
  for (let j = 0; j < M; j++) {
    trailPrefix[j] = s;
    const j2 = (j + 1) % M;
    if (!(PEN[j] && PEN[j2])) continue;
    pos.set([re[j] * S, im[j] * S, 0.01, re[j2] * S, im[j2] * S, 0.01], s * 6);
    const u = j / M;   // 그리는 순서에 따라 금빛 → 흰빛 → 하늘빛
    c0.copy(cA).lerp(cB, Math.min(1, u * 2)); if (u > 0.5) c0.copy(cB).lerp(cC, (u - 0.5) * 2);
    col.set([c0.r, c0.g, c0.b, c0.r, c0.g, c0.b], s * 6);
    s++;
  }
  trailPrefix[M] = s;
  if (trail) { trail.geometry.dispose(); scene.remove(trail); }
  const g = new LineSegmentsGeometry(); g.setPositions(pos); g.setColors(col);
  trail = new LineSegments2(g, trailMat); trail.frustumCulled = false; trail.renderOrder = 2;
  scene.add(trail);
}

/* ---------- 원 (인스턴스 고리) ---------- */
const SEG = 72;
const ringPos = new Float32Array(SEG * 2 * 3);
for (let i = 0; i < SEG; i++) {
  const a0 = (i / SEG) * Math.PI * 2, a1 = ((i + 1) / SEG) * Math.PI * 2;
  ringPos.set([Math.cos(a0), Math.sin(a0), 0, Math.cos(a1), Math.sin(a1), 0], i * 6);
}
const ringGeo = new THREE.InstancedBufferGeometry();
ringGeo.setAttribute('position', new THREE.BufferAttribute(ringPos, 3));
const iCenter = new THREE.InstancedBufferAttribute(new Float32Array(KALL * 3), 3); iCenter.setUsage(THREE.DynamicDrawUsage);
const iRad = new THREE.InstancedBufferAttribute(new Float32Array(KALL), 1);
const iCol = new THREE.InstancedBufferAttribute(new Float32Array(KALL * 4), 4);
ringGeo.setAttribute('iCenter', iCenter); ringGeo.setAttribute('iRad', iRad); ringGeo.setAttribute('iCol', iCol);
const ringMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { uOp: { value: 1 } },
  vertexShader: `attribute vec3 iCenter; attribute float iRad; attribute vec4 iCol; varying vec4 vC;
    void main(){ vC = iCol; vec3 p = iCenter + position * iRad; gl_Position = projectionMatrix*modelViewMatrix*vec4(p,1.0); }`,
  fragmentShader: 'varying vec4 vC; uniform float uOp; void main(){ gl_FragColor = vec4(vC.rgb, vC.a*uOp); }',
});
const rings = new THREE.LineSegments(ringGeo, ringMat); rings.frustumCulled = false; rings.renderOrder = 3; scene.add(rings);

/* 팔 (중심 → 다음 중심) */
const armGeo = new THREE.BufferGeometry();
const armPos = new Float32Array((KALL + 1) * 3), armCol = new Float32Array((KALL + 1) * 3);
armGeo.setAttribute('position', new THREE.BufferAttribute(armPos, 3).setUsage(THREE.DynamicDrawUsage));
armGeo.setAttribute('color', new THREE.BufferAttribute(armCol, 3));
const arms = new THREE.Line(armGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false }));
arms.frustumCulled = false; arms.renderOrder = 4; scene.add(arms);

/* 큰 원의 관절 구슬 */
const JN = 48;
const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 16, 10), new THREE.MeshBasicMaterial({ color: 0xbfd2ff }), JN);
joints.frustumCulled = false; scene.add(joints);
/* 펜 끝 */
function glowTex() {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.2, 'rgba(255,225,160,0.8)'); r.addColorStop(0.5, 'rgba(255,170,80,0.18)'); r.addColorStop(1, 'rgba(255,150,60,0)');
  g.fillStyle = r; g.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c);
}
const tip = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex(), blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, transparent: true }));
tip.scale.setScalar(0.9); tip.renderOrder = 6; scene.add(tip);
const tipLight = new THREE.PointLight(0xffc98a, 6, 8, 2); scene.add(tipLight);

/* 원 N 개 정하기: 반지름·색·깊이 */
let Z = new Float64Array(KALL + 1);
function setN(N) {
  st.N = Math.max(1, Math.min(KALL, Math.round(N)));
  const r0 = RAD[0] || 1;
  // 깊이: 남은 반지름 합에 비례(큰 원이 탑의 대부분) + 순서에 비례하는 몫을 섞는다
  let tot = 0; for (let n = 0; n < st.N; n++) tot += RAD[n];
  let rem = tot;
  for (let n = 0; n <= st.N; n++) {
    const f = n / st.N;
    Z[n] = 0.55 * (rem / tot) + 0.45 * Math.pow(1 - f, 2.4);
    if (n < st.N) rem -= RAD[n];
  }
  const cBig = new THREE.Color(0x7fa8ff), cMid = new THREE.Color(0xc7a0ff), cSmall = new THREE.Color(0xffc887), c = new THREE.Color();
  for (let n = 0; n < st.N; n++) {
    iRad.array[n] = RAD[n] * S;
    const q = Math.min(1, Math.log10(r0 / Math.max(RAD[n], 1e-9)) / 3.2);
    c.copy(cBig).lerp(cMid, Math.min(1, q * 2)); if (q > 0.5) c.copy(cMid).lerp(cSmall, (q - 0.5) * 2);
    const a = Math.max(0.05, 0.75 * Math.pow(RAD[n] / r0, 0.33));
    iCol.array.set([c.r, c.g, c.b, a], n * 4);
    const ca = Math.max(0.12, Math.pow(RAD[n] / r0, 0.25));
    armCol.set([c.r * ca, c.g * ca, c.b * ca], (n + 1) * 3);
  }
  armCol.set([0.6, 0.7, 1.0], 0);
  iRad.needsUpdate = true; iCol.needsUpdate = true; armGeo.attributes.color.needsUpdate = true;
  ringGeo.instanceCount = st.N;
  armGeo.setDrawRange(0, st.N + 1);
  buildTrail();
  if (spec) spec.setN(st.N);
  $('nOut').textContent = st.N.toLocaleString();
  $('nIn').value = Math.log10(st.N);
  renderFormula();
}

/* 사슬 계산 */
const CX = new Float64Array(KALL + 1), CY = new Float64Array(KALL + 1);
function chain(t) {
  const ang = 2 * Math.PI * t;
  let x = 0, y = 0;
  CX[0] = 0; CY[0] = 0;
  for (let n = 0; n < st.N; n++) {
    const a = KF[n] * ang, c = Math.cos(a), s = Math.sin(a);
    x += CR[n] * c - CI[n] * s; y += CR[n] * s + CI[n] * c;
    CX[n + 1] = x; CY[n + 1] = y;
  }
}
const tmpM = new THREE.Matrix4();
function placeChain() {
  const D = DEPTH * st.towerNow;
  for (let n = 0; n <= st.N; n++) {
    const z = Z[n] * D + 0.012;
    armPos[n * 3] = CX[n] * S; armPos[n * 3 + 1] = CY[n] * S; armPos[n * 3 + 2] = z;
    if (n < st.N) { iCenter.array[n * 3] = CX[n] * S; iCenter.array[n * 3 + 1] = CY[n] * S; iCenter.array[n * 3 + 2] = z; }
  }
  iCenter.needsUpdate = true; armGeo.attributes.position.needsUpdate = true;
  for (let j = 0; j < JN; j++) {
    const n = Math.min(j, st.N), r = j < st.N ? Math.max(0.035, Math.min(0.16, Math.sqrt(RAD[j] * S) * 0.06)) : 0.0001;
    tmpM.makeScale(r, r, r).setPosition(armPos[n * 3], armPos[n * 3 + 1], armPos[n * 3 + 2]); joints.setMatrixAt(j, tmpM);
  }
  joints.instanceMatrix.needsUpdate = true;
  const tx = CX[st.N] * S, ty = CY[st.N] * S;
  tip.position.set(tx, ty, 0.03); tipLight.position.set(tx, ty, 0.6);
}

/* ---------- 카메라 연출 ---------- */
// 장면마다 (카메라 위치, 바라볼 곳)을 정한다. 장면이 바뀌면 부드럽게 미끄러져 옮겨 간다.
const SHOTS = [
  { id: 'open', dur: 13, name: '원 탑을 한 바퀴' },
  { id: 'tip', dur: 12, name: '펜 끝 따라가기' },
  { id: 'ride', dur: 12, name: '원 사슬 타고 내려가기' },
  { id: 'side', dur: 10, name: '옆에서 본 탑' },
  { id: 'over', dur: 11, name: '펜 어깨 너머' },
  { id: 'front', dur: 12, name: '정면' },
];
const cam = { pos: new THREE.Vector3(0, 6, 70), tgt: new THREE.Vector3(0, 0, 3), shot: 0, shotT: 0, sTip: new THREE.Vector3(), blend: 0 };
const V = (x, y, z) => new THREE.Vector3(x, y, z);
function shotPose(id, u, T) {
  const D = DEPTH * st.towerNow, tp = cam.sTip;
  switch (id) {
    case 'open': { const a = -0.9 + u * 1.6; return [V(Math.sin(a) * 30, 6 + 4 * Math.sin(u * 3), Math.cos(a) * 30 + 4), V(0, 0, D * 0.45)]; }
    case 'tip': return [V(tp.x + 2.2, tp.y - 3.2, 6.5), V(tp.x, tp.y, 0.3)];
    case 'ride': {
      // 탑 꼭대기(큰 원)에서 펜 쪽으로 사슬을 따라 내려온다
      const n = Math.min(st.N - 1, Math.floor(Math.pow(u, 2.2) * Math.min(st.N, 400)));
      const n2 = Math.min(st.N, n + 25);
      const p = V(CX[n] * S, CY[n] * S, Z[n] * D), q = V(CX[n2] * S, CY[n2] * S, Z[n2] * D);
      return [p.clone().add(V(1.5, 2.5, 5.5 - 3 * u)), q.lerp(tp, 0.5)];
    }
    case 'side': { const a = 1.25 + u * 0.35; return [V(Math.sin(a) * 26, -4 + 6 * u, Math.cos(a) * 26), V(0, 0, D * 0.35)]; }
    case 'over': return [V(tp.x * 0.6 - 3, tp.y * 0.6 + 5, D + 6), V(tp.x * 0.8, tp.y * 0.8, 0)];
    case 'front': default: return [V(Math.sin(u * 0.6 - 0.3) * 4, -1.2, 31), V(0, -1.6, 0)];   // 아래 조작 막대에 가리지 않게 조금 위로
  }
}
function updateCamera(dt) {
  // 펜 끝은 부드럽게 따라간다 (펜이 빨리 튀어도 화면이 흔들리지 않게)
  cam.sTip.lerp(tip.position, 1 - Math.exp(-dt / 0.55));
  if (!st.autoCam) return;
  let id;
  if (st.done) id = 'front';
  else if (st.shotLock) id = st.shotLock;
  else {
    cam.shotT += dt;
    if (cam.shotT > SHOTS[cam.shot].dur) { cam.shotT = 0; cam.shot = (cam.shot + 1) % SHOTS.length; cam.blend = 0; }
    id = SHOTS[cam.shot].id;
  }
  const sh = SHOTS.find((s) => s.id === id) || SHOTS[0];
  const u = st.done ? Math.min(1, (performance.now() - st.doneAt) / 14000) : Math.min(1, cam.shotT / sh.dur);
  const [p, q] = shotPose(id, u);
  cam.blend = Math.min(1, cam.blend + dt / 2.5);
  const tau = 1.6 - 1.2 * cam.blend * cam.blend;     // 장면이 바뀐 직후엔 천천히, 자리 잡은 뒤엔 빠르게 따라간다
  const k = 1 - Math.exp(-dt / tau);
  cam.pos.lerp(p, k); cam.tgt.lerp(q, k);
  camera.position.copy(cam.pos); camera.lookAt(cam.tgt); controls.target.copy(cam.tgt);
  $('shotName').textContent = sh.name;
}
function setAutoCam(on) {
  st.autoCam = on; $('camBtn').setAttribute('aria-pressed', on);
  $('camBtn').textContent = on ? '🎥 자동 카메라' : '🖐 직접 보기';
  if (on) { cam.pos.copy(camera.position); cam.tgt.copy(controls.target); cam.blend = 0; }
  $('shotName').textContent = on ? '' : '끌어서 돌리기 · 휠로 확대';
}

/* ---------- 소리 (Web Audio): 펜이 빠를수록 높게, 펜을 들면 조용히 ---------- */
let ac = null, osc = null, osc2 = null, gain = null, lp = null;
function soundOn(on) {
  st.sound = on; $('sndBtn').setAttribute('aria-pressed', on); $('sndBtn').textContent = on ? '🔊 소리' : '🔈 소리';
  if (on && !ac) {
    ac = new AudioContext(); gain = ac.createGain(); gain.gain.value = 0; lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 900;
    osc = ac.createOscillator(); osc.type = 'triangle'; osc2 = ac.createOscillator(); osc2.type = 'sine';
    osc.connect(lp); osc2.connect(lp); lp.connect(gain); gain.connect(ac.destination); osc.start(); osc2.start();
  }
  if (ac) on ? ac.resume() : gain.gain.setTargetAtTime(0, ac.currentTime, 0.05);
}
let lastTip = new THREE.Vector2();
function sound(dt) {
  if (!st.sound || !ac) return;
  const v = Math.hypot(tip.position.x - lastTip.x, tip.position.y - lastTip.y) / Math.max(dt, 1e-3);
  const j = Math.floor(st.t * M) % M, pen = PEN[j] && st.playing && !st.done;
  const f = 110 + Math.min(500, v * 22);
  osc.frequency.setTargetAtTime(f, ac.currentTime, 0.06); osc2.frequency.setTargetAtTime(f * 1.5, ac.currentTime, 0.06);
  gain.gain.setTargetAtTime(pen ? 0.05 : 0.0, ac.currentTime, 0.08);
}

/* ---------- 수식 (KaTeX) ---------- */
function renderFormula() {
  if (!window.katex) return;
  katex.render(String.raw`z(t)=\sum_{n=1}^{${st.N}} c_{k_n}\,e^{\,i k_n t},\qquad |c_{k_1}|\ge|c_{k_2}|\ge\cdots`, $('formula'), { throwOnError: false, displayMode: true });
}

/* ---------- 진행 ---------- */
let spec = null;
try { spec = new Spectrum($('spec'), data); } catch (e) { console.error(e); $('specWrap').hidden = true; }
setN(st.N);
resize();
renderFormula();
const clock = new THREE.Clock();
function restart() { st.t = 0; st.done = false; st.tower = 1; cam.shot = 0; cam.shotT = 0; cam.blend = 0; }
function loop() {
  requestAnimationFrame(loop);
  const dt = Math.min(0.05, clock.getDelta()), now = performance.now();
  if (st.playing && !st.done) {
    st.t += (dt * st.speed) / DURATION;
    if (st.t >= 1) { st.t = 1 - 1e-9; st.done = true; st.doneAt = now; }
  }
  if (st.done) {
    st.tower = 0;   // 다 그리면 탑을 눕혀 평면 에피사이클로
    if (st.loop && now - st.doneAt > 16000) restart();
  }
  st.towerNow += (st.tower - st.towerNow) * (1 - Math.exp(-dt / 1.4));
  chain(st.t); placeChain();
  const j = Math.min(M, Math.floor(st.t * M));
  trail.geometry.instanceCount = st.done ? trailPrefix[M] : trailPrefix[j];
  const op = st.done ? Math.max(0, 1 - (now - st.doneAt) / 5000) : 1;
  rings.visible = st.circles && op > 0.01; ringMat.uniforms.uOp.value = op;
  arms.visible = st.arms && op > 0.01; arms.material.opacity = 0.95 * op; joints.visible = arms.visible;
  updateCamera(dt);
  if (!st.autoCam) controls.update();
  sky.position.copy(camera.position); sky.material.uniforms.uT.value = now / 1000;
  sound(dt); lastTip.set(tip.position.x, tip.position.y);
  composer.render();
  if (spec) spec.tick(dt);
  $('prog').style.width = `${(st.t * 100).toFixed(2)}%`;
  $('pct').textContent = `${Math.floor(st.t * 100)}%`;
}
loop();
$('loading').classList.add('gone');

/* ---------- 조작 ---------- */
$('playBtn').onclick = () => { st.playing = !st.playing; $('playBtn').textContent = st.playing ? '⏸ 멈춤' : '▶ 그리기'; if (st.done) restart(); };
$('restartBtn').onclick = () => { restart(); st.playing = true; $('playBtn').textContent = '⏸ 멈춤'; };
$('speedIn').oninput = (e) => { st.speed = +e.target.value; $('speedOut').textContent = `${st.speed.toFixed(1)}×`; };
let nTimer = 0;
$('nIn').oninput = (e) => { const N = Math.round(Math.pow(10, +e.target.value)); $('nOut').textContent = N.toLocaleString(); clearTimeout(nTimer); nTimer = setTimeout(() => setN(N), 120); };
$('towerBtn').onclick = () => { st.tower = st.tower ? 0 : 1; $('towerBtn').setAttribute('aria-pressed', !!st.tower); };
$('camBtn').onclick = () => setAutoCam(!st.autoCam);
$('circBtn').onclick = () => { st.circles = !st.circles; $('circBtn').setAttribute('aria-pressed', st.circles); };
$('armBtn').onclick = () => { st.arms = !st.arms; $('armBtn').setAttribute('aria-pressed', st.arms); };
$('sndBtn').onclick = () => soundOn(!st.sound);
$('qIn').onchange = (e) => { st.quality = e.target.value; resize(); };
$('prog').parentElement.onclick = (e) => { const r = e.currentTarget.getBoundingClientRect(); st.t = (e.clientX - r.left) / r.width; st.done = false; st.tower = 1; };
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') { e.preventDefault(); $('playBtn').click(); }
  else if (e.key === 'c' || e.key === 'C') setAutoCam(!st.autoCam);
  else if (e.key === 'r' || e.key === 'R') $('restartBtn').click();
  else if (e.key === 't' || e.key === 'T') $('towerBtn').click();
  else if (e.key === 'h' || e.key === 'H') document.body.classList.toggle('clean');
});
setAutoCam(st.autoCam);
if (reduced) { st.speed = 0.6; }
window.__ep = { st, setN, cam, SHOTS };
