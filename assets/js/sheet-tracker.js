/* 平面图像跟踪 v2：多目标（整纸 & 21 个单面），两级匹配
 *
 * 一级（索引）：所有目标各取少量特征拼成一个大描述子库，每帧先粗匹配，
 *              按「命中数最多且明显领先」判出是哪个目标（哪一页/整纸）。
 * 二级（确认）：只拿选中目标的整套特征（两个尺度）再匹配一次，算单应性出四角。
 *              这样每帧只匹配一次大库 + 一次小库，手机上还能跑。
 *
 *   const t = new SheetTracker({ targets: [{url, kind, page, label}, ...] });
 *   await t.init();
 *   const hit = t.track(video);  // {quad, kind, page, label, aspect, matches} | null
 */
(function (global) {
  "use strict";

  function whenCvReady(fn) {
    if (global.cv && global.cv.Mat) return fn();
    if (global.cv && typeof global.cv.then === "function") return global.cv.then(fn);
    if (global.cv) { global.cv.onRuntimeInitialized = fn; return; }
    setTimeout(() => whenCvReady(fn), 80);
  }

  const REF_W = 1100;

  class SheetTracker {
    constructor(opt) {
      this.opt = Object.assign({
        targets: [],               // [{url, kind:'sheet'|'page', page, label}]
        idxFeatures: 350,          // 每个目标进索引的特征数
        idxScale: 0.55,            // 索引用的尺度（相对 REF_W）
        fullFeatures: 1600,        // 确认阶段每尺度特征数
        fullScales: [1, 0.55],
        frameWidth: 640,
        frameFeatures: 900,
        ratio: 0.78,
        minMatches: 14,
        minIdxMatches: 7,
        lead: 1.35,                // 第一名要比第二名多这么多倍，避免张冠李戴
        idxEvery: 8,               // 每 N 帧才做一次粗定位（其余帧沿用当前目标）
        ransac: 3.0
      }, opt || {});
      this.ready = false;
      this.lastInfo = null;
      this.curIdx = -1;            // 当前锁定的目标
      this.frameNo = 0;
      this.lastFail = true;
    }

    async init() {
      await new Promise(res => whenCvReady(res));
      this.cv = global.cv;
      const t0 = performance.now();
      this.tg = [];
      const descs = [];
      let offset = 0;
      // 先并行把图片全部拉下来，再顺序算特征。
      // 原来是一张一张 await，21 张就要 21 个 RTT，手机 4G 上白白多等好几秒。
      const imgs = await Promise.all(this.opt.targets.map(s => this._load(s.url)));
      for (let i = 0; i < this.opt.targets.length; i++) {
        const spec = this.opt.targets[i];
        const img = imgs[i];
        const idx = this._features(img, Math.round(REF_W * this.opt.idxScale), this.opt.idxFeatures);
        descs.push(idx.des);
        this.tg.push({
          spec: spec, idx: idx, off: offset, n: idx.des.rows, full: null, fullReady: false,
          aspect: img.naturalWidth / img.naturalHeight,
          w: img.naturalWidth, h: img.naturalHeight, img: img
        });
        offset += idx.des.rows;
      }
      // 拼成一个大描述子库（CV_8U，每行 32 字节）
      const total = offset;
      const cols = descs[0].cols;
      this.idxAll = new this.cv.Mat(total, cols, this.cv.CV_8U);
      this.label = new Int32Array(total);
      let at = 0;
      for (let i = 0; i < this.tg.length; i++) {
        const d = descs[i];
        this.idxAll.data.set(d.data, at * cols);
        this.label.fill(i, at, at + d.rows);
        at += d.rows;
        d.delete();
      }
      this.initMs = Math.round(performance.now() - t0);
      this.ready = true;
      return this;
    }

    _load(url) {
      return new Promise((res, rej) => {
        const im = new Image();
        im.onload = () => res(im);
        im.onerror = () => rej(new Error("目标图加载失败：" + url));
        im.src = url;
      });
    }

    _features(img, levelW, maxFeat) {
      const cv = this.cv;
      const levelH = Math.round(levelW * img.naturalHeight / img.naturalWidth);
      const c = document.createElement("canvas");
      c.width = levelW; c.height = levelH;
      c.getContext("2d").drawImage(img, 0, 0, levelW, levelH);
      const src = cv.imread(c), gray = new cv.Mat();
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
      const orb = new cv.ORB(maxFeat);
      const kp = new cv.KeyPointVector(), des = new cv.Mat();
      orb.detectAndCompute(gray, new cv.Mat(), kp, des);
      const k = levelW / REF_W;
      const kx = new Float32Array(kp.size()), ky = new Float32Array(kp.size());
      for (let i = 0; i < kp.size(); i++) {
        const p = kp.get(i);
        kx[i] = (p.pt ? p.pt.x : p.ptx) / k;
        ky[i] = (p.pt ? p.pt.y : p.pty) / k;
      }
      kp.delete(); gray.delete(); src.delete(); orb.delete();
      return { des: des, kx: kx, ky: ky, n: des.rows, tw: REF_W, th: REF_W * levelH / levelW };
    }

    _ensureFull(t) {
      if (t.fullReady) return;
      t.full = this.opt.fullScales.map(s =>
        this._features(t.img, Math.round(REF_W * s), this.opt.fullFeatures));
      t.fullReady = true;
    }

    track(source) {
      if (!this.ready) return null;
      const cv = this.cv;
      const vw = source.videoWidth || source.width;
      const vh = source.videoHeight || source.height;
      if (!vw || !vh) return null;

      const FW = this.opt.frameWidth;
      const FH = Math.round(FW * vh / vw);
      if (!this._c) { this._c = document.createElement("canvas"); this._ctx = this._c.getContext("2d"); }
      const c = this._c;
      if (c.width !== FW || c.height !== FH) { c.width = FW; c.height = FH; }
      this._ctx.drawImage(source, 0, 0, FW, FH);

      const src = cv.imread(c), gray = new cv.Mat();
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
      const orb = new cv.ORB(this.opt.frameFeatures);
      const kp = new cv.KeyPointVector(), des = new cv.Mat();
      orb.detectAndCompute(gray, new cv.Mat(), kp, des);

      const info = { matches: 0, idxTag: "-", idxVotes: 0, why: "", kind: "", page: 0, hOk: false, area: 0 };
      let out = null;

      if (des.rows >= 8) {
        const fx = new Float32Array(kp.size()), fy = new Float32Array(kp.size());
        for (let i = 0; i < kp.size(); i++) {
          const p = kp.get(i);
          fx[i] = p.pt ? p.pt.x : p.ptx;
          fy[i] = p.pt ? p.pt.y : p.pty;
        }

        // ── 一级：粗定位（每 idxEvery 帧一次，或上一帧没锁住时）──
        const needIdx = this.lastFail || this.curIdx < 0 || (this.frameNo % this.opt.idxEvery === 0);
        let pick = -1;
        if (needIdx) {
          const votes = new Int32Array(this.tg.length);
          const bfI = new cv.BFMatcher(cv.NORM_HAMMING, false);
          const knnI = new cv.DMatchVectorVector();
          bfI.knnMatch(des, this.idxAll, knnI, 2);
          for (let i = 0; i < knnI.size(); i++) {
            const g = knnI.get(i);
            if (g.size() < 2) continue;
            const a = g.get(0), b = g.get(1);
            if (a.distance < this.opt.ratio * b.distance) votes[this.label[a.trainIdx]]++;
          }
          knnI.delete(); bfI.delete();

          let best = -1, bestV = 0, secondV = 0;
          for (let i = 0; i < votes.length; i++) {
            if (votes[i] > bestV) { secondV = bestV; bestV = votes[i]; best = i; }
            else if (votes[i] > secondV) secondV = votes[i];
          }
          info.idxVotes = bestV;
          if (best >= 0) info.idxTag = this.tg[best].spec.label || ("#" + best);

          // 领先不够就沿用上一帧的目标（手抖/糊帧时别乱跳）
          if (best >= 0 && bestV >= this.opt.minIdxMatches && bestV >= this.opt.lead * Math.max(1, secondV)) pick = best;
          else if (this.curIdx >= 0 && votes[this.curIdx] >= this.opt.minIdxMatches) pick = this.curIdx;
          else if (best >= 0 && bestV >= this.opt.minIdxMatches) pick = best;
          if (pick < 0) info.why = "noTarget";
        } else {
          pick = this.curIdx;
          info.idxTag = this.tg[pick].spec.label;
          info.idxVotes = -1;         // -1 = 这一帧没跑粗定位，沿用上次
        }

        if (pick >= 0) {
          const t = this.tg[pick];
          this._ensureFull(t);
          // ── 二级：确认 + 单应性 ──
          let bestM = null;
          for (let li = 0; li < t.full.length; li++) {
            const lv = t.full[li];
            const m = this._match(des, lv, fx, fy);
            if (!bestM || m.n > bestM.n) bestM = { n: m.n, s: m.s, d: m.d, lv: lv };
            if (bestM.n >= 120) break;
          }
          info.matches = bestM.n;
          if (bestM.n >= this.opt.minMatches) {
            const m1 = cv.matFromArray(bestM.n, 1, cv.CV_32FC2, bestM.s);
            const m2 = cv.matFromArray(bestM.n, 1, cv.CV_32FC2, bestM.d);
            const Hm = cv.findHomography(m1, m2, cv.RANSAC, this.opt.ransac);
            if (Hm && Hm.rows === 3) {
              info.hOk = true;
              const h = Hm.data64F || Hm.data32F;
              const pr = (x, y) => {
                const w = h[6] * x + h[7] * y + h[8];
                return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
              };
              const tw = bestM.lv.tw, th = bestM.lv.th;
              const quad = [pr(0, 0), pr(tw, 0), pr(tw, th), pr(0, th)];
              const ar = area(quad);
              info.area = Math.round(Math.abs(ar));
              if (!quad.every(p => isFinite(p[0]) && isFinite(p[1]))) info.why = "nan";
              else if (Math.abs(ar) < 0.012 * FW * FH) info.why = "small";
              else if (selfIntersect(quad)) info.why = "self";
              else {
                this.curIdx = pick;
                out = {
                  quad: quad, matches: bestM.n, frameW: FW, frameH: FH,
                  videoW: vw, videoH: vh, aspect: t.aspect,
                  kind: t.spec.kind || "page", page: t.spec.page || 0,
                  label: t.spec.label || ""
                };
              }
            } else info.why = "noH";
            if (Hm) Hm.delete();
            m1.delete(); m2.delete();
          } else info.why = "few";
        }
      } else info.why = "noFrameDes";

      info.kind = out ? out.kind : "";
      info.page = out ? out.page : 0;
      this.lastFail = !out;
      if (!out) this.curIdx = -1;          // 下一帧重新粗定位
      this.frameNo++;
      this.lastInfo = info;
      des.delete(); kp.delete(); gray.delete(); src.delete(); orb.delete();
      return out;
    }

    _match(des, lv, fx, fy) {
      const cv = this.cv;
      const bf = new cv.BFMatcher(cv.NORM_HAMMING, false);
      const knn = new cv.DMatchVectorVector();
      bf.knnMatch(des, lv.des, knn, 2);
      const s = [], d = [];
      for (let i = 0; i < knn.size(); i++) {
        const g = knn.get(i);
        if (g.size() < 2) continue;
        const a = g.get(0), b = g.get(1);
        if (a.distance < this.opt.ratio * b.distance) {
          s.push(lv.kx[a.trainIdx], lv.ky[a.trainIdx]);
          d.push(fx[a.queryIdx], fy[a.queryIdx]);
        }
      }
      knn.delete(); bf.delete();
      return { n: s.length / 2, s: s, d: d };
    }
  }

  function area(q) {
    let s = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4];
      s += a[0] * b[1] - b[0] * a[1];
    }
    return s / 2;
  }

  function selfIntersect(q) {
    const seg = (p, p2, p3, p4) => {
      const d = (p2[0] - p[0]) * (p4[1] - p3[1]) - (p2[1] - p[1]) * (p4[0] - p3[0]);
      if (Math.abs(d) < 1e-9) return false;
      const t = ((p3[0] - p[0]) * (p4[1] - p3[1]) - (p3[1] - p[1]) * (p4[0] - p3[0])) / d;
      const u = ((p3[0] - p[0]) * (p2[1] - p[1]) - (p3[1] - p[1]) * (p2[0] - p[0])) / d;
      return t > 0 && t < 1 && u > 0 && u < 1;
    };
    for (let i = 0; i < 4; i++) {
      for (let j = i + 2; j < 4; j++) {
        if (i === 0 && j === 3) continue;
        if (seg(q[i], q[(i + 1) % 4], q[j], q[(j + 1) % 4])) return true;
      }
    }
    return false;
  }

  SheetTracker.homography = function (w, h, q) {
    const A = [], b = [];
    const pts = [[0, 0], [w, 0], [w, h], [0, h]];
    for (let i = 0; i < 4; i++) {
      const x = pts[i][0], y = pts[i][1], u = q[i][0], v = q[i][1];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    for (let i = 0; i < 8; i++) {
      let p = i;
      for (let k = i + 1; k < 8; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;
      if (Math.abs(A[p][i]) < 1e-12) return null;
      const t = A[i]; A[i] = A[p]; A[p] = t;
      const tb = b[i]; b[i] = b[p]; b[p] = tb;
      for (let k = i + 1; k < 8; k++) {
        const f = A[k][i] / A[i][i];
        if (!f) continue;
        for (let j = i; j < 8; j++) A[k][j] -= f * A[i][j];
        b[k] -= f * b[i];
      }
    }
    const x = new Array(8);
    for (let i = 7; i >= 0; i--) {
      let s = b[i];
      for (let j = i + 1; j < 8; j++) s -= A[i][j] * x[j];
      x[i] = s / A[i][i];
    }
    return [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1];
  };

  global.SheetTracker = SheetTracker;
})(window);
