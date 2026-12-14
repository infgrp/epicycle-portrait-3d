// 주파수 스펙트럼 (Babylon.js): 막대 하나 = 원 하나. 가로는 회전 빠르기 k (부호 = 도는 방향), 높이는 반지름 |c_k| (로그).
// 지금 쓰는 원(큰 순서로 N 개)은 밝게, 나머지는 어둡게. 지금 펜 끝에서 가장 크게 기여하는 원들이 살짝 출렁인다.
export class Spectrum {
  constructor(canvas, data) {
    const B = window.BABYLON;
    this.B = B; this.data = data;
    const engine = this.engine = new B.Engine(canvas, true, { preserveDrawingBuffer: false, stencil: false, antialias: true }, true);
    engine.setHardwareScalingLevel(1 / Math.min(2, window.devicePixelRatio || 1));
    const scene = this.scene = new B.Scene(engine);
    scene.clearColor = new B.Color4(0, 0, 0, 0);
    const cam = this.cam = new B.ArcRotateCamera('c', -Math.PI / 2 + 0.5, 1.12, 30, new B.Vector3(0, 2.2, 0), scene);
    cam.attachControl(canvas, true); cam.lowerRadiusLimit = 12; cam.upperRadiusLimit = 70; cam.wheelPrecision = 20;
    cam.useAutoRotationBehavior = true; cam.autoRotationBehavior.idleRotationSpeed = 0.12; cam.autoRotationBehavior.idleRotationWaitTime = 3000;
    new B.HemisphericLight('h', new B.Vector3(0.2, 1, 0.3), scene).intensity = 0.9;
    const glow = new B.GlowLayer('g', scene, { blurKernelSize: 24 }); glow.intensity = 0.25;
    // 바닥 축
    const axis = B.MeshBuilder.CreateLines('ax', { points: [new B.Vector3(-13, 0, 0), new B.Vector3(13, 0, 0)] }, scene); axis.color = new B.Color3(0.45, 0.5, 0.8);
    const z0 = B.MeshBuilder.CreateLines('z0', { points: [new B.Vector3(0, 0, -1.5), new B.Vector3(0, 7.5, -1.5)] }, scene); z0.color = new B.Color3(0.35, 0.38, 0.6);
    // 막대 (thin instance)
    const box = this.box = B.MeshBuilder.CreateBox('b', { size: 1 }, scene);
    const mat = new B.StandardMaterial('m', scene); mat.disableLighting = true; mat.emissiveColor = B.Color3.White(); box.material = mat;
    const c = data.c, n = c.length;
    const amax = Math.hypot(c[0][1], c[0][2]) || 1;
    const kmax = Math.max(...c.map((q) => Math.abs(q[0])));
    this.X = new Float32Array(n); this.Hh = new Float32Array(n);
    const lk = Math.log1p(kmax);
    for (let i = 0; i < n; i++) {
      const k = c[i][0], a = Math.hypot(c[i][1], c[i][2]);
      this.X[i] = Math.sign(k) * (Math.log1p(Math.abs(k)) / lk) * 12;
      this.Hh[i] = Math.max(0.04, 7 * (1 + Math.log10(a / amax) / 4.2));
    }
    this.mats = new Float32Array(n * 16); this.cols = new Float32Array(n * 4);
    this.n = n; this.N = n; this.pulse = 0;
    this.writeMatrices(); this.setN(n);
    box.thinInstanceSetBuffer('matrix', this.mats, 16, false);
    box.thinInstanceSetBuffer('color', this.cols, 4, false);
    // 글자 (축 이름)
    const lab = (txt, x, y, col) => {
      const dt = new B.DynamicTexture('t', { width: 512, height: 128 }, scene, true); dt.hasAlpha = true;
      dt.drawText(txt, null, 84, 'bold 64px "IBM Plex Sans KR", "Malgun Gothic", sans-serif', col, 'transparent', true);
      const p = B.MeshBuilder.CreatePlane('p', { width: 4, height: 1 }, scene); p.position.set(x, y, 0);
      const m = new B.StandardMaterial('pm', scene); m.diffuseTexture = dt; m.emissiveColor = B.Color3.White(); m.disableLighting = true; m.useAlphaFromDiffuseTexture = true; m.backFaceCulling = false;
      p.material = m; p.billboardMode = B.Mesh.BILLBOARDMODE_ALL; glow.addExcludedMesh(p);
    };
    lab('← 시계 방향', -9.5, -1.1, '#9fb4ff'); lab('반시계 방향 →', 9.5, -1.1, '#ffcf8a'); lab('k = 0', 0, -1.1, '#cfd6ff');
    engine.runRenderLoop(() => scene.render());
    new ResizeObserver(() => engine.resize()).observe(canvas);
  }
  writeMatrices(lead = 0, upto = this.n) {
    const M = this.B.Matrix, tmp = M.Identity();
    for (let i = 0; i < upto; i++) {
      const h = this.Hh[i] * (i < lead ? 1 + 0.08 * Math.sin(this.pulse * 6 + i) : 1);
      const w = i < 60 ? 0.16 : 0.06;
      M.ComposeToRef(new this.B.Vector3(w, h, w), this.B.Quaternion.Identity(), new this.B.Vector3(this.X[i], h / 2, 0), tmp);
      tmp.copyToArray(this.mats, i * 16);
    }
  }
  setN(N) {
    this.N = N;
    for (let i = 0; i < this.n; i++) {
      const on = i < N, k = this.data.c[i][0];
      const warm = k > 0, f = Math.min(1, i / 400);
      const r = warm ? 1.0 : 0.45 + 0.2 * f, g = warm ? 0.72 - 0.25 * f : 0.62 + 0.1 * f, b = warm ? 0.35 : 1.0;
      const s = on ? 0.3 + 0.7 * Math.pow(1 - Math.min(1, i / this.n), 3) : 0.08;
      this.cols.set([r * s, g * s, b * s, 1], i * 4);
    }
    if (this.box.thinInstanceCount) this.box.thinInstanceBufferUpdated('color');
  }
  tick(dt) {
    this.pulse += dt;
    this.writeMatrices(12, 12);   // 출렁이는 큰 원 12 개만 다시 쓴다
    this.box.thinInstanceBufferUpdated('matrix');
  }
}
