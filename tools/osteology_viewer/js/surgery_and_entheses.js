// SPDX-License-Identifier: AGPL-3.0-only
// Orthopedic Surgical Hardware Synthesizer & 734 TA2 Morphable Enthesis Atlas
"use strict";

// =========================================================================
// LIVE BONE SURGERY, OSTEOTOMY & ORTHOPEDIC HARDWARE ENGINE (Stage 3, v40)
// =========================================================================
const SURGERY_CATALOG = [
  { id: 0,  name: "None (Native Intact Anatomy)", cpt: "Native", region: "FullSkeleton206", pairFrac: 0, hasResect: false,
    approach: "No surgical intervention", desc: "Unaltered native CT osteology." },
  { id: 1,  name: "Tile C3 Pelvis ORIF ('Watermelon' Repair)", cpt: "CPT 27218", region: "PelvisSacrum", pairFrac: 5, hasResect: false,
    approach: "Pfannenstiel / Ilioinguinal + Percutaneous Posterior SI",
    desc: "Reconstructs 15-shard closed Tile C3 pelvic ring shatter with 6-hole symphyseal, 10-hole right pelvic brim & 6-hole left iliac recon plates + 20 cortical screws + 4 bilateral S1/S2 7.3 mm percutaneous SI lag screws." },
  { id: 2,  name: "Lumbar Pedicle Screw-Rod Fusion + PEEK TLIF Cage", cpt: "CPT 22842 + 22630", region: "FullSkeleton206", pairFrac: 0, hasResect: false,
    approach: "Posterior Midline Lumbar (Wiltse / TLIF)",
    desc: "6.5 mm polyaxial Ti pedicle screws in anodized blue tulips, dual 5.5 mm mirror CoCrMo lordotic rods, transverse cross-link & radiolucent PEEK interbody cage tracked by 3 bright Ti radiographic marker pins." },
  { id: 3,  name: "Lumbar Decompressive Laminectomy (Bone Removal)", cpt: "CPT 63047", region: "LumbarVertebraL4", pairFrac: 0, hasResect: true,
    approach: "Midline Posterior Subperiosteal Lumbar",
    desc: "Watertight curved U-trough resection of spinous process & bilateral laminae exposing the spinal canal & cauda equina, with optional stabilizing bilateral pedicle screws." },
  { id: 4,  name: "Parietal Craniotomy + MatrixNEURO Perforated Ti Mesh", cpt: "CPT 62146", region: "CraniumMandible", pairFrac: 0, hasResect: true,
    approach: "Frontoparietal Scalp Flap & 3-Burr-Hole Craniotomy",
    desc: "Watertight cranial vault osteotomy with 3 corner burr holes & 6 mm annular diploe rim, bridged by a conformal smooth circular-ring Ti-6Al-4V cranioplasty mesh & 12 anodized micro-screws." },
  { id: 5,  name: "Femoral Intramedullary (IM) Nail + Hip Lag Screws", cpt: "CPT 27506", region: "FemurRight", pairFrac: 1, hasResect: false,
    approach: "Greater Trochanteric Percutaneous Portal",
    desc: "Anatomically bowed 11 mm Ti-6Al-4V intramedullary nail centered down the femoral canal with 2 proximal cephalomedullary CoCrMo hip lag screws into the femoral head & 2 distal locking bolts." },
  { id: 6,  name: "Lateral Femur 4.5 mm LCP Locking Plate (12-Hole)", cpt: "CPT 27507", region: "FemurRight", pairFrac: 3, hasResect: false,
    approach: "Lateral Subvastus Femoral Approach",
    desc: "Surface-conformal anodized sapphire-blue 12-hole 4.5 mm broad LCP locking plate + 8 exact ray-measured bicortical Ti screws spanning a reduced AO 32-B2 butterfly wedge fracture." },
  { id: 7,  name: "Tibial IM Nail + Lateral Fibular 1/3-Tubular Plate", cpt: "CPT 27759", region: "LowerLegRight", pairFrac: 6, hasResect: false,
    approach: "Suprapatellar Semi-Extended + Lateral Fibular",
    desc: "Curved 10 mm Herzog-bend tibial IM nail with 4 CoCrMo interlocking bolts paired with a conformal 6-hole anodized fibular 1/3-tubular plate across reduced AO 42-A2 oblique fractures." },
  { id: 8,  name: "Clavicle S-Curved 3.5 mm Anatomical LCP Plate", cpt: "CPT 23515", region: "ClavicleRight", pairFrac: 8, hasResect: false,
    approach: "Direct Superior Infraclavicular Approach",
    desc: "Pre-contoured S-shaped 7-hole superior anodized clavicle LCP plate + 6 vertical bicortical Ti screws neutralizing SCM upward pull across a reduced midshaft clavicle fracture." },
  { id: 9,  name: "Total Hip Arthroplasty (Neck Cut + CoCrMo + PMMA + Cup)", cpt: "CPT 27130", region: "FemurRight", pairFrac: 0, hasResect: true,
    approach: "Posterior (Moore) / Direct Anterior Hip",
    desc: "45-deg femoral neck osteotomy sparing the greater trochanter, CoCrMo tapered stem & 32 mm mirror prosthetic head, radiopaque BaSO4 PMMA bone cement mantle & porous Ti acetabular cup w/ 2 dome screws." },
  { id: 10, name: "Transfemoral Amputation + Osseointegrated OPRA Ti", cpt: "CPT 27590", region: "FullSkeleton206", pairFrac: 0, hasResect: true,
    approach: "Distal-Third Femoral Osteotomy & Myoplasty",
    desc: "Complete surgical removal of patella, tibia, fibula & 26 pedal bones with watertight distal femoral stump, reconstructed with an osseointegrated OPRA Ti threaded fixture & CoCrMo abutment." },
  { id: 11, name: "5th Rib Partial Costectomy + MatrixRIB Ti Splint", cpt: "CPT 21600", region: "ThoracicCage", pairFrac: 0, hasResect: true,
    approach: "Posterolateral Thoracotomy (5th ICS)",
    desc: "Watertight 62 mm segmental anterolateral resection of the 5th rib exposing dual-zone osteotomy stumps, bridged by a curved anodized Ti MatrixRIB splint & 6 bicortical rib screws." },
];

function disposeSurgeryCache() {
  const sc = state.surgeryCache;
  if (!sc) return;
  try {
    if (sc.vao) gl.deleteVertexArray(sc.vao);
    for (const b of (sc.vbos || [])) gl.deleteBuffer(b);
    if (sc.ibo) gl.deleteBuffer(sc.ibo);
  } catch (_) {}
  state.surgeryCache = null;
}

function sV3Add(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
function sV3Sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function sV3Mul(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
function sV3Dot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function sV3Cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function sV3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function sV3Lerp(a, b, t) { return [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t]; }
function sOrthoBasis(axis) {
  const a = v3Norm(axis);
  const ref = Math.abs(a[1]) < 0.85 ? [0, 1, 0] : [1, 0, 0];
  const u = v3Norm(sV3Cross(ref, a));
  const v = sV3Cross(a, u);
  return [u, v, a];
}
function sArrBBox(arr) {
  let mnx=1e9,mny=1e9,mnz=1e9, mxx=-1e9,mxy=-1e9,mxz=-1e9;
  for (let i = 0; i < arr.length; i += 3) {
    if (arr[i]<mnx) mnx=arr[i]; if (arr[i]>mxx) mxx=arr[i];
    if (arr[i+1]<mny) mny=arr[i+1]; if (arr[i+1]>mxy) mxy=arr[i+1];
    if (arr[i+2]<mnz) mnz=arr[i+2]; if (arr[i+2]>mxz) mxz=arr[i+2];
  }
  return { mn:[mnx,mny,mnz], mx:[mxx,mxy,mxz], ctr:[(mnx+mxx)*0.5,(mny+mxy)*0.5,(mnz+mxz)*0.5],
           span:[Math.max(1e-4,mxx-mnx), Math.max(1e-4,mxy-mny), Math.max(1e-4,mxz-mnz)] };
}
function sProbeSurface(solid, orig, outDir, fallbackThick) {
  const d = v3Norm(outDir), pos = solid.posF, idx = solid.idx;
  let hiT = -1e9, loT = 1e9, hiP = null, hiN = null, loP = null;
  for (let t = 0; t + 2 < idx.length; t += 3) {
    const i0 = idx[t]*3, i1 = idx[t+1]*3, i2 = idx[t+2]*3;
    const v0x=pos[i0], v0y=pos[i0+1], v0z=pos[i0+2];
    const e1x=pos[i1]-v0x, e1y=pos[i1+1]-v0y, e1z=pos[i1+2]-v0z;
    const e2x=pos[i2]-v0x, e2y=pos[i2+1]-v0y, e2z=pos[i2+2]-v0z;
    const px = d[1]*e2z - d[2]*e2y, py = d[2]*e2x - d[0]*e2z, pz = d[0]*e2y - d[1]*e2x;
    const det = e1x*px + e1y*py + e1z*pz;
    if (Math.abs(det) < 1e-10) continue;
    const inv = 1.0 / det;
    const tx = orig[0]-v0x, ty = orig[1]-v0y, tz = orig[2]-v0z;
    const u = (tx*px + ty*py + tz*pz) * inv;
    if (u < -1e-4 || u > 1.0001) continue;
    const qx = ty*e1z - tz*e1y, qy = tz*e1x - tx*e1z, qz = tx*e1y - ty*e1x;
    const v = (d[0]*qx + d[1]*qy + d[2]*qz) * inv;
    if (v < -1e-4 || u + v > 1.0001) continue;
    const dist = (e2x*qx + e2y*qy + e2z*qz) * inv;
    if (dist > hiT) {
      hiT = dist;
      hiP = [orig[0]+d[0]*dist, orig[1]+d[1]*dist, orig[2]+d[2]*dist];
      let nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      if (nx*d[0] + ny*d[1] + nz*d[2] < 0) { nx = -nx; ny = -ny; nz = -nz; }
      hiN = [nx, ny, nz];
    }
    if (dist < loT) {
      loT = dist;
      loP = [orig[0]+d[0]*dist, orig[1]+d[1]*dist, orig[2]+d[2]*dist];
    }
  }
  if (hiP) {
    const span = hiT - loT;
    return { hit: true, nearP: hiP, nearN: hiN, farP: loP, thick: span > 0.004 ? span : fallbackThick };
  }
  return { hit: false, nearP: orig, nearN: d, farP: sV3Sub(orig, sV3Mul(d, fallbackThick)), thick: fallbackThick };
}
function sRaycastLine(solid, orig, dir) {
  const d = v3Norm(dir), pos = solid.posF, idx = solid.idx, hits = [];
  for (let t = 0; t + 2 < idx.length; t += 3) {
    const i0 = idx[t]*3, i1 = idx[t+1]*3, i2 = idx[t+2]*3;
    const v0x=pos[i0], v0y=pos[i0+1], v0z=pos[i0+2];
    const e1x=pos[i1]-v0x, e1y=pos[i1+1]-v0y, e1z=pos[i1+2]-v0z;
    const e2x=pos[i2]-v0x, e2y=pos[i2+1]-v0y, e2z=pos[i2+2]-v0z;
    const px = d[1]*e2z - d[2]*e2y, py = d[2]*e2x - d[0]*e2z, pz = d[0]*e2y - d[1]*e2x;
    const det = e1x*px + e1y*py + e1z*pz;
    if (Math.abs(det) < 1e-10) continue;
    const inv = 1.0 / det;
    const tx = orig[0]-v0x, ty = orig[1]-v0y, tz = orig[2]-v0z;
    const u = (tx*px + ty*py + tz*pz) * inv;
    if (u < -1e-4 || u > 1.0001) continue;
    const qx = ty*e1z - tz*e1y, qy = tz*e1x - tx*e1z, qz = tx*e1y - ty*e1x;
    const v = (d[0]*qx + d[1]*qy + d[2]*qz) * inv;
    if (v < -1e-4 || u + v > 1.0001) continue;
    hits.push((e2x*qx + e2y*qy + e2z*qz) * inv);
  }
  hits.sort((a, b) => a - b);
  return hits;
}
function sMeasureFirstSolidChord(solid, headPos, dirIntoBone, fallbackThick) {
  const allHits = sRaycastLine(solid, headPos, dirIntoBone);
  const fwd = [];
  for (const h of allHits) {
    if (h < -0.0020) continue;
    if (fwd.length > 0 && Math.abs(h - fwd[fwd.length - 1]) < 0.0009) continue;
    fwd.push(h);
  }
  if (fwd.length >= 2 && fwd[0] < 0.012) {
    const tEntry = Math.max(0.0, fwd[0]);
    const wall = Math.max(0.0025, fwd[1] - tEntry);
    return { hit: true, tEntry, wall, totalLen: tEntry + wall };
  }
  return { hit: false, tEntry: 0.004, wall: fallbackThick, totalLen: 0.004 + fallbackThick };
}
function sBuildZeroClipPlateFrames(solids, spineIn, normalsIn, halfW, smoothPasses = 2) {
  const n = spineIn.length;
  if (n < 2 || normalsIn.length !== n) return [];
  const spine = spineIn.map(p => p.slice());
  const normals = normalsIn.map(nm => nm.slice());
  for (let pass = 0; pass < smoothPasses; ++pass) {
    const pp = spine.map(p => p.slice()), np = normals.map(nm => nm.slice());
    for (let i = 1; i + 1 < n; ++i) {
      spine[i] = [0.25*pp[i-1][0]+0.5*pp[i][0]+0.25*pp[i+1][0],
                  0.25*pp[i-1][1]+0.5*pp[i][1]+0.25*pp[i+1][1],
                  0.25*pp[i-1][2]+0.5*pp[i][2]+0.25*pp[i+1][2]];
      normals[i] = v3Norm([0.25*np[i-1][0]+0.5*np[i][0]+0.25*np[i+1][0],
                           0.25*np[i-1][1]+0.5*np[i][1]+0.25*np[i+1][1],
                           0.25*np[i-1][2]+0.5*np[i][2]+0.25*np[i+1][2]]);
    }
  }
  let frames = [];
  const buildBasis = () => {
    frames = [];
    for (let i = 0; i < n; ++i) {
      const tang = v3Norm(i === 0 ? sV3Sub(spine[1], spine[0]) : (i + 1 === n ? sV3Sub(spine[n-1], spine[n-2]) : sV3Sub(spine[i+1], spine[i-1])));
      const nrm = v3Norm(normals[i]);
      const side = v3Norm(sV3Cross(tang, nrm));
      const up = v3Norm(sV3Cross(side, tang));
      frames.push({ pos: spine[i], tang, side, up });
    }
  };
  buildBasis();
  if (solids && solids.length > 0) {
    for (let i = 0; i < n; ++i) {
      let maxPush = 0.0;
      for (const wf of [-0.95, -0.48, 0.0, 0.48, 0.95]) {
        const probeP = sV3Add(frames[i].pos, sV3Mul(frames[i].side, wf * halfW));
        for (const sol of solids) {
          if (!sol) continue;
          const hits = sRaycastLine(sol, probeP, frames[i].up);
          for (const h of hits) {
            if (h > -0.012 && h < 0.018 && h > maxPush) maxPush = h;
          }
        }
      }
      if (maxPush > 0.0) {
        spine[i] = sV3Add(spine[i], sV3Mul(frames[i].up, maxPush));
      }
    }
    buildBasis();
  }
  return frames;
}
function sExtractCenterlineY(solid, nPts, u0, u1) {
  const bb = sArrBBox(solid.posF), pos = solid.posF, nv = pos.length / 3;
  const band = Math.max(0.008, (u1 - u0) * bb.span[1] / Math.max(1, nPts - 1));
  const pts = [];
  for (let i = 0; i < nPts; ++i) {
    const t = nPts > 1 ? i / (nPts - 1) : 0.5;
    const y = bb.mn[1] + (u0 + (u1 - u0) * t) * bb.span[1];
    let sx = 0, sz = 0, cnt = 0;
    for (let v = 0; v < nv; ++v) {
      if (Math.abs(pos[v*3+1] - y) <= band) { sx += pos[v*3]; sz += pos[v*3+2]; ++cnt; }
    }
    pts.push(cnt > 0 ? [sx / cnt, y, sz / cnt] : [bb.ctr[0], y, bb.ctr[2]]);
  }
  for (let p = 0; p < 2; ++p) {
    const cp = pts.map(q => q.slice());
    for (let i = 1; i + 1 < nPts; ++i) {
      pts[i][0] = 0.25*cp[i-1][0] + 0.5*cp[i][0] + 0.25*cp[i+1][0];
      pts[i][2] = 0.25*cp[i-1][2] + 0.5*cp[i][2] + 0.25*cp[i+1][2];
    }
  }
  return pts;
}
function sExtractCenterlineX(solid, nPts, u0, u1, leftToRight) {
  const bb = sArrBBox(solid.posF), pos = solid.posF, nv = pos.length / 3;
  const band = Math.max(0.006, (u1 - u0) * bb.span[0] / Math.max(1, nPts - 1));
  const pts = [];
  for (let i = 0; i < nPts; ++i) {
    const t = nPts > 1 ? i / (nPts - 1) : 0.5;
    const f = u0 + (u1 - u0) * t;
    const x = leftToRight ? (bb.mn[0] + f * bb.span[0]) : (bb.mx[0] - f * bb.span[0]);
    let sy = 0, sz = 0, cnt = 0;
    for (let v = 0; v < nv; ++v) {
      if (Math.abs(pos[v*3] - x) <= band) { sy += pos[v*3+1]; sz += pos[v*3+2]; ++cnt; }
    }
    pts.push(cnt > 0 ? [x, sy / cnt, sz / cnt] : [x, bb.ctr[1], bb.ctr[2]]);
  }
  for (let p = 0; p < 2; ++p) {
    const cp = pts.map(q => q.slice());
    for (let i = 1; i + 1 < nPts; ++i) {
      pts[i][1] = 0.25*cp[i-1][1] + 0.5*cp[i][1] + 0.25*cp[i+1][1];
      pts[i][2] = 0.25*cp[i-1][2] + 0.5*cp[i][2] + 0.25*cp[i+1][2];
    }
  }
  return pts;
}
function sFindFemoralHeadCenter(solid, sgnLat) {
  const bb = sArrBBox(solid.posF), pos = solid.posF;
  let pmnx = 1e9, pmxx = -1e9;
  for (let i = 0; i < pos.length; i += 3) {
    if ((pos[i+1] - bb.mn[1]) / bb.span[1] > 0.86) {
      if (pos[i] < pmnx) pmnx = pos[i];
      if (pos[i] > pmxx) pmxx = pos[i];
    }
  }
  const pspan = Math.max(0.02, pmxx - pmnx);
  let sx = 0, sy = 0, sz = 0, cnt = 0;
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i], y = pos[i+1], z = pos[i+2];
    const uMed = sgnLat < 0 ? (pmxx - x) / pspan : (x - pmnx) / pspan;
    if ((y - bb.mn[1]) / bb.span[1] > 0.90 && uMed < 0.44) { sx += x; sy += y; sz += z; ++cnt; }
  }
  return cnt > 0 ? [sx / cnt, sy / cnt, sz / cnt]
                 : [(pmnx + pmxx)*0.5 - sgnLat*0.28*pspan, bb.mn[1] + 0.945*bb.span[1], bb.ctr[2]];
}
function sMakeMorphMapper(solid) {
  const bbF = sArrBBox(solid.posF), bbM = sArrBBox(solid.posM), bbA = sArrBBox(solid.posA);
  const mapTo = (p, bbT) => [
    bbT.mn[0] + ((p[0] - bbF.mn[0]) / bbF.span[0]) * bbT.span[0],
    bbT.mn[1] + ((p[1] - bbF.mn[1]) / bbF.span[1]) * bbT.span[1],
    bbT.mn[2] + ((p[2] - bbF.mn[2]) / bbF.span[2]) * bbT.span[2],
  ];
  return { toM: p => mapTo(p, bbM), toA: p => mapTo(p, bbA), jid: solid.jid.length > 0 ? solid.jid[0] : 0 };
}

class SurgMeshBuilder {
  constructor(mapper, matId) {
    this.mapper = mapper; this.matId = matId; this.jid = mapper ? mapper.jid : 0;
    this.posF = []; this.normF = []; this.posM = []; this.normM = []; this.posA = [];
    this.mat = []; this.ao = []; this.jids = []; this.idx = [];
  }
  addV(p, n, ao = 0.91) {
    const id = this.posF.length / 3;
    const nn = v3Norm(n);
    const pm = this.mapper ? this.mapper.toM(p) : p;
    const pa = this.mapper ? this.mapper.toA(p) : p;
    this.posF.push(p[0], p[1], p[2]);
    this.normF.push(nn[0], nn[1], nn[2]);
    this.posM.push(pm[0], pm[1], pm[2]);
    this.normM.push(nn[0], nn[1], nn[2]);
    this.posA.push(pa[0], pa[1], pa[2]);
    this.mat.push(this.matId);
    this.ao.push(ao);
    this.jids.push(this.jid);
    return id;
  }
  tri(a, b, c) { this.idx.push(a, b, c); }
  quad(a, b, c, d) { this.idx.push(a, b, c, a, c, d); }
  addSphere(c, r, stacks = 12, slices = 18, ao = 0.95) {
    const base = this.posF.length / 3;
    for (let st = 0; st <= stacks; ++st) {
      const phi = Math.PI * st / stacks, sp = Math.sin(phi), cp = Math.cos(phi);
      for (let sl = 0; sl <= slices; ++sl) {
        const th = 2 * Math.PI * sl / slices;
        const n = [sp * Math.cos(th), cp, sp * Math.sin(th)];
        this.addV(sV3Add(c, sV3Mul(n, r)), n, ao);
      }
    }
    const row = slices + 1;
    for (let st = 0; st < stacks; ++st) {
      for (let sl = 0; sl < slices; ++sl) {
        const a = base + st * row + sl, b = a + 1, d = a + row, cc = d + 1;
        this.tri(a, d, b); this.tri(b, d, cc);
      }
    }
  }
  addLathe(origin, axis, zs, rs, aos, slices = 12) {
    const [u, v, a] = sOrthoBasis(axis);
    const base = this.posF.length / 3, rings = zs.length;
    for (let i = 0; i < rings; ++i) {
      const r = Math.max(0, rs[i]), ao = aos[i] !== undefined ? aos[i] : 0.90;
      const ip = i > 0 ? i - 1 : i, inx = i + 1 < rings ? i + 1 : i;
      const dz = zs[inx] - zs[ip], dr = rs[inx] - rs[ip];
      for (let s = 0; s <= slices; ++s) {
        const th = 2 * Math.PI * s / slices;
        const rad = sV3Add(sV3Mul(u, Math.cos(th)), sV3Mul(v, Math.sin(th)));
        const p = sV3Add(sV3Add(origin, sV3Mul(a, zs[i])), sV3Mul(rad, r));
        let n = sV3Sub(sV3Mul(rad, dz), sV3Mul(a, dr));
        if (sV3Len(n) < 1e-7) n = i === 0 ? sV3Mul(a, -1) : a;
        this.addV(p, n, ao);
      }
    }
    const row = slices + 1;
    for (let i = 0; i + 1 < rings; ++i) {
      for (let s = 0; s < slices; ++s) {
        const p00 = base + i * row + s, p01 = p00 + 1, p10 = p00 + row, p11 = p10 + 1;
        this.tri(p00, p01, p11); this.tri(p00, p11, p10);
      }
    }
  }
  addScrew(headPos, dir, lenM, shaftR, headR, headH, pitchM, thrFrac, washer = false, slices = 12) {
    const zs = [], rs = [], aos = [];
    const push = (z, r, ao) => { zs.push(z); rs.push(r); aos.push(ao); };
    push(-headH*0.55, 0, 0.22); push(-headH*0.55, headR*0.44, 0.26);
    push(-headH, headR*0.48, 0.65); push(-headH, headR*0.86, 0.96);
    push(-headH*0.65, headR, 0.95); push(-headH*0.15, headR*0.96, 0.88);
    if (washer) {
      push(-headH*0.08, headR*1.48, 0.91); push(headH*0.16, headR*1.48, 0.84); push(headH*0.20, shaftR*1.05, 0.74);
    } else {
      push(0.0005, shaftR*1.05, 0.74);
    }
    const tipL = Math.min(lenM*0.14, shaftR*2.1);
    const tEnd = Math.max(0.003, lenM - tipL);
    const tStart = Math.max(0.0018, tEnd * (1.0 - Math.max(0.25, Math.min(0.95, thrFrac))));
    if (tStart > 0.0025) push(tStart, shaftR*0.95, 0.84);
    const rootR = shaftR * 0.72;
    const nT = Math.max(3, Math.min(26, Math.round((tEnd - tStart) / Math.max(0.001, pitchM))));
    const p = (tEnd - tStart) / nT;
    for (let i = 0; i < nT; ++i) {
      const z0 = tStart + i * p;
      push(z0 + 0.16*p, rootR, 0.52); push(z0 + 0.50*p, shaftR, 0.96); push(z0 + 0.88*p, rootR, 0.52);
    }
    push(lenM - tipL*0.35, rootR*0.65, 0.78); push(lenM, 0, 0.82);
    this.addLathe(headPos, dir, zs, rs, aos, slices);
  }
  addSweptTube(pts, rads, slices = 14, capEnds = true, ao = 0.93) {
    const n = pts.length;
    if (n < 2) return;
    let [u, v] = sOrthoBasis(sV3Sub(pts[1], pts[0]));
    const base = this.posF.length / 3;
    for (let i = 0; i < n; ++i) {
      const ti = v3Norm(i === 0 ? sV3Sub(pts[1], pts[0]) : (i + 1 === n ? sV3Sub(pts[n-1], pts[n-2]) : sV3Sub(pts[i+1], pts[i-1])));
      u = v3Norm(sV3Sub(u, sV3Mul(ti, sV3Dot(u, ti))));
      v = sV3Cross(ti, u);
      const r = rads[i];
      for (let s = 0; s <= slices; ++s) {
        const th = 2 * Math.PI * s / slices;
        const rad = sV3Add(sV3Mul(u, Math.cos(th)), sV3Mul(v, Math.sin(th)));
        this.addV(sV3Add(pts[i], sV3Mul(rad, r)), rad, ao);
      }
    }
    const row = slices + 1;
    for (let i = 0; i + 1 < n; ++i) {
      for (let s = 0; s < slices; ++s) {
        const a = base + i * row + s, b = a + 1, c = a + row, d = c + 1;
        this.tri(a, b, d); this.tri(a, d, c);
      }
    }
    if (capEnds) { this.addSphere(pts[0], rads[0]*0.98, 5, slices, ao); this.addSphere(pts[n-1], rads[n-1]*0.98, 5, slices, ao); }
  }
  addBox(ctr, axX, axY, axZ, hx, hy, hz, ao = 0.90) {
    const x = sV3Mul(v3Norm(axX), hx), y = sV3Mul(v3Norm(axY), hy), z = sV3Mul(v3Norm(axZ), hz);
    const c = [
      sV3Sub(sV3Sub(sV3Sub(ctr, x), y), z), sV3Sub(sV3Sub(sV3Add(ctr, x), y), z),
      sV3Sub(sV3Add(sV3Add(ctr, x), y), z), sV3Sub(sV3Add(sV3Sub(ctr, x), y), z),
      sV3Add(sV3Sub(sV3Sub(ctr, x), y), z), sV3Add(sV3Sub(sV3Add(ctr, x), y), z),
      sV3Add(sV3Add(sV3Add(ctr, x), y), z), sV3Add(sV3Add(sV3Sub(ctr, x), y), z),
    ];
    const fcs = [[0,3,2,1],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,4,7,3],[1,2,6,5]];
    const fns = [sV3Mul(v3Norm(axZ),-1), v3Norm(axZ), sV3Mul(v3Norm(axY),-1), v3Norm(axY), sV3Mul(v3Norm(axX),-1), v3Norm(axX)];
    for (let f = 0; f < 6; ++f) {
      this.quad(this.addV(c[fcs[f][0]], fns[f], ao), this.addV(c[fcs[f][1]], fns[f], ao),
                this.addV(c[fcs[f][2]], fns[f], ao), this.addV(c[fcs[f][3]], fns[f], ao));
    }
  }
  addConformalPlateFrames(frames, halfW, thick, nHoles, standoff = 0.0006) {
    const n = frames.length;
    if (n < 2) return;
    const w0 = halfW, w1 = halfW*0.78, t0 = standoff, t1 = standoff + thick*0.30, t2 = standoff + thick;
    const prof = [[-w1,t0],[w1,t0],[w0,t1],[w0,t2*0.76+t1*0.24],[w1,t2],[-w1,t2],[-w0,t2*0.76+t1*0.24],[-w0,t1]];
    const base = this.posF.length / 3;
    for (let i = 0; i < n; ++i) {
      const s = i / (n - 1);
      const side = frames[i].side, up = frames[i].up;
      const endT = Math.sqrt(Math.max(0.18, Math.min(1.0, 1.0 - Math.pow(2*s - 1, 8))));
      const hW = nHoles > 1 ? (0.86 + 0.14 * Math.pow(0.5 + 0.5*Math.cos(s*(nHoles-1)*2*Math.PI), 1.5)) : 1.0;
      const ws = endT * hW;
      for (let k = 0; k < 8; ++k) {
        const px = prof[k][0]*ws, py = prof[k][1];
        const p = sV3Add(sV3Add(frames[i].pos, sV3Mul(side, px)), sV3Mul(up, py));
        const vn = v3Norm(sV3Add(sV3Mul(side, px / w0), sV3Mul(up, (py - (t0+t2)*0.5) / (thick*0.5))));
        this.addV(p, vn, k <= 1 ? 0.58 : (k === 4 || k === 5 ? 0.96 : 0.86));
      }
    }
    for (let i = 0; i + 1 < n; ++i) {
      for (let k = 0; k < 8; ++k) {
        const kn = (k + 1) % 8;
        const a = base + i*8 + k, b = base + i*8 + kn, c = base + (i+1)*8 + k, d = base + (i+1)*8 + kn;
        this.tri(a, c, d); this.tri(a, d, b);
      }
    }
    const cap = (rowIdx, capN, flip) => {
      let cx = 0, cy = 0, cz = 0;
      for (let k = 0; k < 8; ++k) {
        const vi = base + rowIdx*8 + k;
        cx += this.posF[vi*3]; cy += this.posF[vi*3+1]; cz += this.posF[vi*3+2];
      }
      const cid = this.addV([cx*0.125, cy*0.125, cz*0.125], capN, 0.86);
      for (let k = 0; k < 8; ++k) {
        const kn = (k + 1) % 8, v0 = base + rowIdx*8 + k, v1 = base + rowIdx*8 + kn;
        if (flip) this.tri(cid, v1, v0); else this.tri(cid, v0, v1);
      }
    };
    cap(0, sV3Mul(frames[0].tang, -1), false);
    cap(n - 1, frames[n - 1].tang, true);
  }
  addConformalPlate(spine, normals, halfW, thick, nHoles, standoff = 0.0006) {
    const frames = sBuildZeroClipPlateFrames([], spine, normals, halfW, 0);
    this.addConformalPlateFrames(frames, halfW, thick, nHoles, standoff);
  }
  addPedicleTulip(basePos, outDir, rodDir, outerR = 0.0056, heightM = 0.0135) {
    const up = v3Norm(outDir);
    const rdir = v3Norm(sV3Sub(rodDir, sV3Mul(up, sV3Dot(rodDir, up))));
    const earSide = v3Norm(sV3Cross(up, rdir));
    this.addLathe(basePos, up, [-0.002, 0.0005, 0.0038, 0.0044],
                  [outerR*0.55, outerR*0.92, outerR, outerR*0.95], [0.72, 0.88, 0.94, 0.82], 14);
    const earT = outerR*0.44, earW = outerR*0.86, earH = (heightM - 0.0036)*0.5;
    for (const sgn of [-1, 1]) {
      const ec = sV3Add(sV3Add(basePos, sV3Mul(up, 0.0038 + earH)), sV3Mul(earSide, sgn*(outerR - earT*0.5)));
      this.addBox(ec, earSide, up, rdir, earT*0.55, earH, earW*0.82, 0.93);
    }
  }
  addCup(ctr, openDir, rIn, rOut, rings = 10, slices = 20) {
    const zs = [], rs = [], aos = [];
    for (let i = 0; i <= rings; ++i) {
      const ang = i * (0.5 * Math.PI / rings);
      zs.push(-Math.cos(ang)*rOut); rs.push(Math.sin(ang)*rOut); aos.push(0.91);
    }
    zs.push(0.0006); rs.push(0.5*(rOut + rIn)); aos.push(0.96);
    for (let i = rings; i >= 0; --i) {
      const ang = i * (0.5 * Math.PI / rings);
      zs.push(-Math.cos(ang)*rIn); rs.push(Math.sin(ang)*rIn); aos.push(0.60);
    }
    this.addLathe(ctr, openDir, zs, rs, aos, slices);
  }
}

function sIsDistalLegPart(name, rightSide) {
  const suf = rightSide ? "_R" : "_L";
  if (!name.endsWith(suf)) return false;
  return name.startsWith("Patella") || name.startsWith("KneeMenisci") ||
         name.startsWith("Tibia") || name.startsWith("Fibula") || name.startsWith("Foot") ||
         name.startsWith("Tal_") || name.startsWith("Cal_") || name.startsWith("Nav_") ||
         name.startsWith("Cub_") || name.startsWith("MedCun_") || name.startsWith("InterCun_") ||
         name.startsWith("LatCun_");
}

function applySurgerySelection(procId) {
  const cat = SURGERY_CATALOG.find(c => c.id === procId) || SURGERY_CATALOG[0];
  if (procId === 0) {
    state.fracPattern = 0;
    return;
  }
  if (cat.pairFrac > 0 && state.surgPairFrac) {
    state.fracPattern = cat.pairFrac;
    state.fracDisp = state.surgGap;
  } else {
    state.fracPattern = 0;
  }
}

function getActiveSurgeryCache(m) {
  const proc = state.surgProc;
  if (!m || proc === 0) {
    if (state.surgeryCache) disposeSurgeryCache();
    return null;
  }
  const cacheKey = `${m.key}|${proc}|${state.surgHardware?1:0}|${state.surgRight?1:0}`;
  if (state.surgeryCache && state.surgeryCache.key === cacheKey) return state.surgeryCache;
  disposeSurgeryCache();

  const parts = m.parts || [];
  const findPt = (nm) => parts.find(p => p.name === nm) || null;
  const sideSuf = state.surgRight ? "_R" : "_L";
  const sgnLat = state.surgRight ? -1.0 : 1.0;
  const replacedParts = new Set();
  const builders = [];
  const clippedSolids = [];
  const comps = [];
  let screws = 0, plates = 0, rods = 0, cages = 0, resected = 0, massG = 0;

  const addComp = (b, name, cat, alloy, lenMm, diaMm, g) => {
    if (b.idx.length === 0) return;
    builders.push(b);
    comps.push({ name, cat, alloy, lenMm: Math.round(lenMm), diaMm: diaMm.toFixed(1), g });
    massG += g;
    if (cat === "Screw") ++screws;
    else if (cat === "Plate" || cat === "Mesh") ++plates;
    else if (cat === "Rod" || cat === "Nail") ++rods;
    else if (cat === "Cage" || cat === "Prosthesis") ++cages;
  };

  if (proc === 1) {
    // 1. Tile C3 ("Watermelon") Shattered Pelvis ORIF Reconstruction
    const ptR = findPt("Pelvis_R"), ptL = findPt("Pelvis_L"), ptS = findPt("Sacrum");
    if (ptR && ptL && ptS && state.surgHardware) {
      const sR = extractPartSolid(m, ptR), sL = extractPartSolid(m, ptL), sS = extractPartSolid(m, ptS);
      const bbR = sArrBBox(sR.posF), bbL = sArrBBox(sL.posF), bbS = sArrBBox(sS.posF);
      const mpR = sMakeMorphMapper(sR), mpL = sMakeMorphMapper(sL), mpS = sMakeMorphMapper(sS);
      // A. Anterior Symphyseal 6-Hole Plate + 6 Zero-Clip Flush First-Chord Screws
      const ySym = 0.5*(bbR.mn[1] + bbL.mn[1]) + 0.25*bbR.span[1];
      const zAnt = Math.max(bbR.mx[2], bbL.mx[2]);
      const xSpan = Math.min(0.054, 0.40*(bbL.mx[0] - bbR.mn[0]));
      const spPts = [], spNrm = [];
      for (let i = 0; i < 17; ++i) {
        const x = -xSpan + 2*xSpan*(i/16);
        const dir = v3Norm([x*0.25, 0.42, 0.90]);
        const pr = sProbeSurface(x < 0 ? sR : sL, [x, ySym + 0.005*Math.abs(x/xSpan), zAnt - 0.025], dir, 0.018);
        spPts.push(pr.hit ? pr.nearP : [x, ySym, zAnt - 0.008]);
        spNrm.push(pr.hit ? v3Norm(sV3Add(sV3Mul(pr.nearN, 0.65), sV3Mul(dir, 0.35))) : dir);
      }
      const symStand = 0.0008, symThick = 0.0034, symHw = 0.0055;
      const symFrames = sBuildZeroClipPlateFrames([sR, sL], spPts, spNrm, symHw, 3);
      const bSym = new SurgMeshBuilder(mpS, 29);
      bSym.addConformalPlateFrames(symFrames, symHw, symThick, 6, symStand);
      addComp(bSym, "Anterior Symphyseal 6-Hole Recon Plate", "Plate", "Anodized Ti-6Al-4V", xSpan*2000, 11.0, 14.5);
      for (const k of [1, 3, 6, 10, 13, 15]) {
        const up = symFrames[k].up, p = sV3Add(symFrames[k].pos, sV3Mul(up, symStand + symThick + 0.0003));
        const ch = sMeasureFirstSolidChord(p[0] < 0 ? sR : sL, p, sV3Mul(up, -1), 0.018);
        const sl = Math.max(0.012, Math.min(0.032, ch.totalLen + 0.0008));
        const bs = new SurgMeshBuilder(p[0] < 0 ? mpR : mpL, 25);
        bs.addScrew(p, sV3Mul(up, -1), sl, 0.00185, 0.0032, 0.0016, 0.0013, 0.88);
        addComp(bs, "Symphyseal 3.5 mm Cortical Screw", "Screw", "Ti-6Al-4V", sl*1000, 3.5, 1.4);
      }
      // B. Right Pelvic Brim 10-Hole Plate + 8 Zero-Air First-Chord Screws
      const bPts = [], bNrm = [];
      for (let i = 0; i < 19; ++i) {
        const u = i / 18;
        const orig = [bbR.mx[0] - (0.28 + 0.52*u)*bbR.span[0], bbR.mn[1] + (0.36 + 0.46*Math.pow(u,0.92))*bbR.span[1], bbR.mn[2] + (0.80 - 0.36*u + 0.06*Math.sin(u*Math.PI))*bbR.span[2]];
        const dir = v3Norm([-0.52 - 0.24*u, 0.46, 0.72 - 0.34*u]);
        const pr = sProbeSurface(sR, orig, dir, 0.018);
        bPts.push(pr.nearP); bNrm.push(v3Norm(sV3Add(sV3Mul(pr.nearN, 0.55), sV3Mul(dir, 0.45))));
      }
      const brStand = 0.0009, brThick = 0.0036, brHw = 0.0056;
      const brFrames = sBuildZeroClipPlateFrames([sR], bPts, bNrm, brHw, 3);
      const bBrim = new SurgMeshBuilder(mpR, 29);
      bBrim.addConformalPlateFrames(brFrames, brHw, brThick, 10, brStand);
      addComp(bBrim, "Right Pelvic Brim 10-Hole Recon Plate", "Plate", "Anodized Ti-6Al-4V", 145, 11.2, 22.8);
      for (let hi = 0; hi < 8; ++hi) {
        const k = 1 + Math.floor(hi * 16 / 7), up = brFrames[k].up, p = sV3Add(brFrames[k].pos, sV3Mul(up, brStand + brThick + 0.0003));
        let sdir = sV3Mul(up, -1);
        let ch = sMeasureFirstSolidChord(sR, p, sdir, 0.011);
        if (!ch.hit) {
          const altDir = v3Norm(sV3Add(sV3Mul(sdir, 0.85), sV3Mul(v3Norm(sV3Sub(bbR.ctr, p)), 0.45)));
          const ch2 = sMeasureFirstSolidChord(sR, p, altDir, 0.011);
          if (ch2.hit) { sdir = altDir; ch = ch2; }
        }
        const sl = ch.hit ? Math.max(0.009, Math.min(0.026, ch.totalLen + 0.0005)) : 0.011;
        const bs = new SurgMeshBuilder(mpR, 25);
        bs.addScrew(p, sdir, sl, 0.00185, 0.0032, 0.0016, 0.0013, 0.88);
        addComp(bs, "Right Pelvic Brim Screw", "Screw", "Ti-6Al-4V", sl*1000, 3.5, 1.8);
      }
      // C. Left Iliac Wing 6-Hole Plate + 6 Zero-Clip Flush First-Chord Screws
      const liPts = [], liNrm = [];
      for (let i = 0; i < 13; ++i) {
        const u = i / 12;
        const orig = [bbL.mn[0] + (0.54 + 0.28*u)*bbL.span[0], bbL.mn[1] + (0.62 + 0.24*u)*bbL.span[1], bbL.mn[2] + (0.36 + 0.42*u)*bbL.span[2]];
        const dir = v3Norm([0.78, 0.24, 0.56]);
        const pr = sProbeSurface(sL, orig, dir, 0.014);
        liPts.push(pr.nearP); liNrm.push(v3Norm(sV3Add(sV3Mul(pr.nearN, 0.55), sV3Mul(dir, 0.45))));
      }
      const liStand = 0.0008, liThick = 0.0034, liHw = 0.0054;
      const liFrames = sBuildZeroClipPlateFrames([sL], liPts, liNrm, liHw, 2);
      const bLi = new SurgMeshBuilder(mpL, 29);
      bLi.addConformalPlateFrames(liFrames, liHw, liThick, 6, liStand);
      addComp(bLi, "Left Iliac Wing LC3 6-Hole Plate", "Plate", "Anodized Ti-6Al-4V", 88, 10.8, 13.6);
      for (let hi = 0; hi < 6; ++hi) {
        const k = 1 + Math.floor(hi * 10 / 5), up = liFrames[k].up, p = sV3Add(liFrames[k].pos, sV3Mul(up, liStand + liThick + 0.0003));
        const ch = sMeasureFirstSolidChord(sL, p, sV3Mul(up, -1), 0.010);
        const sl = Math.max(0.009, Math.min(0.015, ch.totalLen + 0.0004));
        const bs = new SurgMeshBuilder(mpL, 25);
        bs.addScrew(p, sV3Mul(up, -1), sl, 0.00185, 0.0032, 0.0016, 0.0013, 0.88);
        addComp(bs, "Left Iliac Wing Screw", "Screw", "Ti-6Al-4V", sl*1000, 3.5, 1.3);
      }
      // D. Bilateral Percutaneous S1 & S2 7.3 mm Cannulated SI Lag Screws + Washers
      for (let si = 0; si < 2; ++si) {
        const isR = si === 0, ps = isR ? -1 : 1, sol = isR ? sR : sL, bbp = isR ? bbR : bbL, mp = isR ? mpR : mpL;
        for (let lv = 0; lv < 2; ++lv) {
          const ys = bbS.mn[1] + (lv === 0 ? 0.76 : 0.62)*bbS.span[1];
          const zs = bbS.mn[2] + (lv === 0 ? 0.44 : 0.40)*bbS.span[2];
          const tgt = [bbS.ctr[0] + ps*0.008, ys, zs];
          const ld = v3Norm([ps*0.94, -0.04, -0.34]);
          const pr = sProbeSurface(sol, [bbp.ctr[0], ys, zs - 0.014], ld, 0.08);
          const ent = pr.hit ? sV3Add(pr.nearP, sV3Mul(ld, 0.002)) : [bbS.ctr[0]+ps*0.095, ys, zs-0.028];
          const dir = v3Norm(sV3Sub(tgt, ent));
          const sl = Math.max(0.064, Math.min(0.098, sV3Len(sV3Sub(tgt, ent))));
          const bs = new SurgMeshBuilder(mp, 25);
          bs.addScrew(ent, dir, sl, 0.00365, 0.0062, 0.0032, 0.0028, 0.36, true, 14);
          addComp(bs, `${isR?"Right":"Left"} ${lv===0?"S1":"S2"} Percutaneous SI Lag Screw`, "Screw", "Ti-6Al-4V (7.3mm)", sl*1000, 7.3, 11.4);
        }
      }
    }
  } else if (proc === 2) {
    // 2. Lumbar Pedicle Screw-Rod Fusion + Radiolucent PEEK TLIF Cage + 3 Ti Marker Pins
    let levels = [];
    if (findPt("L3") && findPt("L4") && findPt("L5")) levels = ["L3", "L4", "L5"];
    else if (findPt("L4")) levels = ["L4"];
    if (levels.length > 0 && state.surgHardware) {
      const rodR = [], rodL = [];
      let lastBb = null, prevBb = null, lastMp = null, minSpinousZ = 1e9;
      for (const lv of levels) {
        const pt = findPt(lv), sol = extractPartSolid(m, pt), bb = sArrBBox(sol.posF), mp = sMakeMorphMapper(sol);
        lastMp = mp;
        if (bb.mn[2] < minSpinousZ) minSpinousZ = bb.mn[2];
        for (let si = 0; si < 2; ++si) {
          const ps = si === 0 ? -1 : 1;
          const tgt = [bb.ctr[0] + ps*0.14*bb.span[0], bb.mn[1] + 0.54*bb.span[1], bb.mn[2] + 0.86*bb.span[2]];
          const entG = [bb.ctr[0] + ps*0.23*bb.span[0], bb.mn[1] + 0.56*bb.span[1], bb.mn[2] + 0.34*bb.span[2]];
          const outD = v3Norm(sV3Sub(entG, tgt));
          const pr = sProbeSurface(sol, entG, outD, 0.042);
          const hd = pr.hit ? sV3Add(pr.nearP, sV3Mul(outD, 0.0025)) : entG;
          const sd = v3Norm(sV3Sub(tgt, hd));
          const sl = Math.max(0.038, Math.min(0.052, sV3Len(sV3Sub(tgt, hd))));
          const bs = new SurgMeshBuilder(mp, 25);
          bs.addScrew(hd, sd, sl, 0.00325, 0.0046, 0.0026, 0.0027, 0.85);
          addComp(bs, `${lv} ${si===0?"Right":"Left"} 6.5 mm Pedicle Screw`, "Screw", "Ti-6Al-4V", sl*1000, 6.5, 6.2);
          const tBase = sV3Add(hd, sV3Mul(outD, 0.0018)), rSeat = sV3Add(tBase, sV3Mul(outD, 0.0085));
          const bt = new SurgMeshBuilder(mp, 29);
          bt.addPedicleTulip(tBase, outD, [0, 1, 0]);
          addComp(bt, `${lv} ${si===0?"R":"L"} Polyaxial Tulip`, "Plate", "Anodized Ti-6Al-4V", 13.8, 11.6, 3.8);
          const bc = new SurgMeshBuilder(mp, 28);
          bc.addLathe(sV3Add(rSeat, sV3Mul(outD, 0.003)), outD, [-0.0022,0.0018,0.0020,0.0004], [0.0042,0.0042,0.0022,0.0018], [0.82,0.96,0.58,0.28], 12);
          addComp(bc, `${lv} ${si===0?"R":"L"} CoCrMo Set-Screw`, "Screw", "CoCrMo", 4.2, 8.4, 1.2);
          if (si === 0) rodR.push(rSeat); else rodL.push(rSeat);
        }
        if (prevBb && lv === levels[levels.length - 1]) {
          const cCtr = [0.5*(prevBb.ctr[0]+bb.ctr[0]), 0.5*(prevBb.mn[1]+bb.mx[1]), bb.mn[2]+0.68*bb.span[2]];
          const dh = Math.max(0.009, Math.min(0.014, prevBb.mn[1] - bb.mx[1] + 0.0025));
          const bp = new SurgMeshBuilder(mp, 30);
          bp.addBox(cCtr, [1,0,0], [0,1,0], [0,0,1], 0.0125, dh*0.48, 0.0095, 0.88);
          addComp(bp, "L4-L5 Radiolucent PEEK TLIF Cage", "Cage", "Medical PEEK (~110 HU)", 25, dh*1000, 4.4);
          const bm = new SurgMeshBuilder(mp, 25);
          for (const mo of [[-0.0085,0,0.0045],[0,0,0],[0.0085,0,-0.0045]]) {
            bm.addSweptTube([sV3Add(cCtr,[mo[0],-dh*0.44,mo[2]]), sV3Add(cCtr,[mo[0],dh*0.44,mo[2]])], [0.00085,0.00085], 8, true, 0.96);
          }
          addComp(bm, "PEEK Cage 3x Ti Radiographic Markers", "Cage", "Ti-6Al-4V Pins", dh*880, 1.7, 0.3);
        }
        prevBb = bb; lastBb = bb;
      }
      if (levels.length === 1) {
        const r0 = rodR[0], l0 = rodL[0];
        rodR.splice(0, 1, sV3Add(r0,[0,0.026,0.0015]), r0, sV3Add(r0,[0,-0.026,0.0015]));
        rodL.splice(0, 1, sV3Add(l0,[0,0.026,0.0015]), l0, sV3Add(l0,[0,-0.026,0.0015]));
        const cCtr = [lastBb.ctr[0], lastBb.mn[1]-0.0055, lastBb.mn[2]+0.70*lastBb.span[2]];
        const bp = new SurgMeshBuilder(lastMp, 30);
        bp.addBox(cCtr, [1,0,0], [0,1,0], [0,0,1], 0.0135, 0.0054, 0.0098, 0.88);
        addComp(bp, "L4 Radiolucent PEEK TLIF Cage", "Cage", "Medical PEEK (~110 HU)", 27, 10.8, 4.6);
        const bm = new SurgMeshBuilder(lastMp, 25);
        for (const mx of [-0.009, 0, 0.009]) {
          bm.addSweptTube([sV3Add(cCtr,[mx,-0.0046,mx>0?0.002:-0.002]), sV3Add(cCtr,[mx,0.0046,mx>0?0.002:-0.002])], [0.0009,0.0009], 8, true, 0.96);
        }
        addComp(bm, "PEEK Cage 3x Ti Radiographic Markers", "Cage", "Ti-6Al-4V Pins", 9.2, 1.8, 0.3);
      } else {
        for (const rp of [rodR, rodL]) {
          rp.unshift(sV3Add(rp[0], sV3Mul(v3Norm(sV3Sub(rp[0], rp[1])), 0.011)));
          rp.push(sV3Add(rp[rp.length-1], sV3Mul(v3Norm(sV3Sub(rp[rp.length-1], rp[rp.length-2])), 0.011)));
        }
      }
      for (const [nm, rp] of [["Right 5.5 mm CoCrMo Lordotic Rod", rodR], ["Left 5.5 mm CoCrMo Lordotic Rod", rodL]]) {
        const br = new SurgMeshBuilder(lastMp, 28);
        br.addSweptTube(rp, rp.map(() => 0.00275), 14, true, 0.96);
        addComp(br, nm, "Rod", "CoCrMo (ASTM F1537)", 95, 5.5, 18.5);
      }
      let mr, ml, rdR, rdL;
      if (rodR.length >= 4) {
        mr = sV3Lerp(rodR[1], rodR[2], 0.50);
        ml = sV3Lerp(rodL[1], rodL[2], 0.50);
        rdR = v3Norm(sV3Sub(rodR[1], rodR[2]));
        rdL = v3Norm(sV3Sub(rodL[1], rodL[2]));
      } else {
        mr = sV3Lerp(rodR[0], rodR[1], 0.35);
        ml = sV3Lerp(rodL[0], rodL[1], 0.35);
        rdR = v3Norm(sV3Sub(rodR[0], rodR[1]));
        rdL = v3Norm(sV3Sub(rodL[0], rodL[1]));
      }
      const clearZ = Math.min(Math.min(mr[2], ml[2]) - 0.008, minSpinousZ - 0.006);
      const midR = [mr[0]*0.72 + ml[0]*0.28, mr[1], clearZ];
      const midC = [0.5*(mr[0]+ml[0]), 0.5*(mr[1]+ml[1]), clearZ - 0.003];
      const midL = [mr[0]*0.28 + ml[0]*0.72, ml[1], clearZ];
      const bx = new SurgMeshBuilder(lastMp, 29);
      bx.addLathe(mr, rdR, [-0.0042,-0.0038,0.0038,0.0042], [0.0032,0.0046,0.0046,0.0032], [0.75,0.95,0.95,0.75], 14);
      bx.addLathe(ml, rdL, [-0.0042,-0.0038,0.0038,0.0042], [0.0032,0.0046,0.0046,0.0032], [0.75,0.95,0.95,0.75], 14);
      bx.addSweptTube([mr, midR, midC, midL, ml], [0.0028,0.0022,0.0022,0.0022,0.0028], 12, true, 0.94);
      addComp(bx, "Transverse Cross-Link Connector", "Rod", "Anodized Ti-6Al-4V", sV3Len(sV3Sub(ml,mr))*1000, 4.4, 6.8);
    }
  } else if (proc === 3) {
    // 3. Lumbar Decompressive Laminectomy (smooth curved U-trough posterior arch resection!)
    const tgts = [];
    if (findPt("L4")) tgts.push("L4");
    if (findPt("L3") && findPt("L5")) tgts.push("L3");
    for (const tn of tgts) {
      const pt = findPt(tn), sol = extractPartSolid(m, pt), bb = sArrBBox(sol.posF);
      const zCut = bb.mn[2] + 0.44*bb.span[2], xH = 0.30*bb.span[0];
      const fLam = (x, y, z) => {
        const xn = (x - bb.ctr[0]) / Math.max(0.005, xH);
        return z - (zCut - 0.017 * Math.min(xn*xn, 2.2));
      };
      const kept = clipSolidJs(sol, fLam, [0, 0, 1], false, 17, false);
      replacedParts.add(tn); clippedSolids.push(kept); ++resected;
      if (state.surgHardware && tn === "L4") {
        const mp = sMakeMorphMapper(sol);
        for (const ps of [-1, 1]) {
          const tgt = [bb.ctr[0]+ps*0.14*bb.span[0], bb.mn[1]+0.54*bb.span[1], bb.mn[2]+0.86*bb.span[2]];
          const ent = [bb.ctr[0]+ps*0.28*bb.span[0], bb.mn[1]+0.56*bb.span[1], bb.mn[2]+0.34*bb.span[2]];
          const bs = new SurgMeshBuilder(mp, 25);
          bs.addScrew(ent, v3Norm(sV3Sub(tgt, ent)), 0.044, 0.0032, 0.0046, 0.0026, 0.0027, 0.85);
          addComp(bs, `L4 ${ps<0?"Right":"Left"} Stabilizing Pedicle Screw`, "Screw", "Ti-6Al-4V", 44, 6.5, 6.0);
        }
      }
    }
  } else if (proc === 4) {
    // 4. Frontoparietal Craniotomy (6 mm diploe rim) + Smooth MatrixNEURO Circular Ti Ring Mesh
    const hPt = findPt("Head") || findPt(state.surgRight ? "Parietal_R" : "Parietal_L");
    if (hPt) {
      const sol = extractPartSolid(m, hPt), bb = sArrBBox(sol.posF), mp = sMakeMorphMapper(sol);
      const vCtr = [bb.ctr[0], bb.mn[1] + 0.56*bb.span[1], bb.mn[2] + 0.44*bb.span[2]];
      const outD = v3Norm([sgnLat*0.78, 0.56, 0.24]);
      const prC = sProbeSurface(sol, vCtr, outD, 0.007);
      const cCtr = prC.hit ? prC.nearP : sV3Add(vCtr, sV3Mul(outD, 0.078));
      const nOut = prC.hit ? prC.nearN : outD;
      const [tU, tV] = sOrthoBasis(nOut);
      const hx = 0.026, hy = 0.021, rc = 0.009;
      const burrs = [[-hx + rc, hy - rc], [hx - rc, hy - rc], [0, -hy + 0.006]];
      const fCr = (x, y, z) => {
        const rx = x-cCtr[0], ry = y-cCtr[1], rz = z-cCtr[2];
        if (rx*nOut[0]+ry*nOut[1]+rz*nOut[2] < -0.026) return 0.05;
        const u = rx*tU[0]+ry*tU[1]+rz*tU[2], v = rx*tV[0]+ry*tV[1]+rz*tV[2];
        const qx = Math.abs(u)-(hx-rc), qy = Math.abs(v)-(hy-rc);
        let d = Math.hypot(Math.max(qx,0), Math.max(qy,0)) + Math.min(Math.max(qx,qy), 0) - rc;
        for (const bh of burrs) d = Math.min(d, Math.hypot(u-bh[0], v-bh[1]) - 0.0052);
        return d;
      };
      const kept = clipSolidJs(sol, fCr, nOut, false, 17, true);
      replacedParts.add(hPt.name); clippedSolids.push(kept); ++resected;
      if (state.surgHardware) {
        const bm = new SurgMeshBuilder(mp, 25);
        const muM = hx + 0.0115, mvM = hy + 0.0115, thick = 0.0012;
        const projUV = (u, v) => {
          const tp = sV3Add(sV3Add(cCtr, sV3Mul(tU, u)), sV3Mul(tV, v));
          const rd = v3Norm(sV3Sub(tp, vCtr));
          const pr = sProbeSurface(sol, vCtr, rd, 0.007);
          const sn = pr.hit ? pr.nearN : rd, sp = pr.hit ? pr.nearP : tp;
          return { pb: sV3Add(sp, sV3Mul(sn, 0.0005)), pt: sV3Add(sp, sV3Mul(sn, 0.0005 + thick)), sn };
        };
        const addRing = (cu, cv, rxi, ryi, rxo, ryo, segs, sp) => {
          const it = [], ib = [], ot = [], ob = [], ni = [], no = [];
          for (let s = 0; s < segs; ++s) {
            const ang = 2*Math.PI*s/segs, ca = Math.cos(ang), sa = Math.sin(ang);
            const sc = Math.sign(ca)*Math.pow(Math.abs(ca), sp), ss = Math.sign(sa)*Math.pow(Math.abs(sa), sp);
            const pi = projUV(cu + rxi*sc, cv + ryi*ss), po = projUV(cu + rxo*sc, cv + ryo*ss);
            it.push(pi.pt); ib.push(pi.pb); ni.push(pi.sn); ot.push(po.pt); ob.push(po.pb); no.push(po.sn);
          }
          for (let s = 0; s < segs; ++s) {
            const a = s, b = (s+1)%segs, rO = v3Norm(sV3Sub(ot[a], it[a])), rI = sV3Mul(rO, -1);
            bm.quad(bm.addV(it[a],ni[a],0.95), bm.addV(ot[a],no[a],0.95), bm.addV(ot[b],no[b],0.95), bm.addV(it[b],ni[b],0.95));
            bm.quad(bm.addV(ib[a],sV3Mul(ni[a],-1),0.52), bm.addV(ib[b],sV3Mul(ni[b],-1),0.52), bm.addV(ob[b],sV3Mul(no[b],-1),0.52), bm.addV(ob[a],sV3Mul(no[a],-1),0.52));
            bm.quad(bm.addV(ot[a],rO,0.82), bm.addV(ob[a],rO,0.65), bm.addV(ob[b],rO,0.65), bm.addV(ot[b],rO,0.82));
            bm.quad(bm.addV(it[a],rI,0.75), bm.addV(it[b],rI,0.75), bm.addV(ib[b],rI,0.58), bm.addV(ib[a],rI,0.58));
          }
        };
        const addStrut = (u0, v0, u1, v1, hw) => {
          const pts = [], nrm = [];
          for (let i = 0; i <= 8; ++i) {
            const q = projUV(u0+(u1-u0)*(i/8), v0+(v1-v0)*(i/8));
            pts.push(sV3Sub(q.pb, sV3Mul(q.sn, 0.0005))); nrm.push(q.sn);
          }
          const b0 = bm.posF.length / 3;
          for (let i = 0; i < pts.length; ++i) {
            const tg = v3Norm(i===0 ? sV3Sub(pts[1],pts[0]) : (i+1===pts.length ? sV3Sub(pts[i],pts[i-1]) : sV3Sub(pts[i+1],pts[i-1])));
            const sd = v3Norm(sV3Cross(tg, nrm[i])), up = v3Norm(sV3Cross(sd, tg));
            bm.addV(sV3Add(sV3Sub(pts[i],sV3Mul(sd,hw)), sV3Mul(up,0.00055)), sV3Mul(up,-1), 0.56);
            bm.addV(sV3Add(sV3Add(pts[i],sV3Mul(sd,hw)), sV3Mul(up,0.00055)), sV3Mul(up,-1), 0.56);
            bm.addV(sV3Add(sV3Add(pts[i],sV3Mul(sd,hw)), sV3Mul(up,0.00055+thick)), up, 0.95);
            bm.addV(sV3Add(sV3Sub(pts[i],sV3Mul(sd,hw)), sV3Mul(up,0.00055+thick)), up, 0.95);
          }
          for (let i = 0; i + 1 < pts.length; ++i) {
            for (let k = 0; k < 4; ++k) {
              const kn = (k+1)%4, a = b0+i*4+k, b = b0+i*4+kn, c = b0+(i+1)*4+k, d = b0+(i+1)*4+kn;
              bm.tri(a, c, d); bm.tri(a, d, b);
            }
          }
        };
        addRing(0, 0, hx - 0.0015, hy - 0.0015, muM, mvM, 56, 0.62);
        const su = (2*(hx-0.002))/4, sv = (2*(hy-0.002))/3;
        for (let r = 0; r < 3; ++r) {
          const cv = -(hy-0.002) + (r+0.5)*sv;
          addStrut(-(hx+0.001), cv, hx+0.001, cv, 0.00115);
          for (let c = 0; c < 4; ++c) addRing(-(hx-0.002)+(c+0.5)*su, cv, 0.0033, 0.0033, 0.0052, 0.0052, 18, 1.0);
        }
        for (let c = 0; c < 4; ++c) {
          const cu = -(hx-0.002) + (c+0.5)*su;
          addStrut(cu, -(hy+0.001), cu, hy+0.001, 0.00115);
        }
        addComp(bm, "MatrixNEURO Dynamic Titanium Ring Mesh", "Mesh", "Ti-6Al-4V (Grade 5)", muM*2000, mvM*2000, 9.4);
        for (let s = 0; s < 12; ++s) {
          const ang = s*(2*Math.PI/12)+0.22, ca = Math.cos(ang), sa = Math.sin(ang);
          const q = projUV(Math.sign(ca)*Math.pow(Math.abs(ca),0.62)*(hx+0.0046), Math.sign(sa)*Math.pow(Math.abs(sa),0.62)*(hy+0.0046));
          const bs = new SurgMeshBuilder(mp, 29);
          bs.addScrew(sV3Add(q.pt, sV3Mul(q.sn, 0.0002)), sV3Mul(q.sn, -1), 0.0055, 0.00095, 0.0019, 0.0009, 0.0008, 0.86, false, 10);
          addComp(bs, `Cranial Micro-Screw #${s+1}`, "Screw", "Anodized Ti (1.5mm)", 5.5, 1.5, 0.12);
        }
      }
    }
  } else if (proc === 5) {
    // 5. Antegrade Curved Femoral IM Nail + Proximal Hip Lag Screws + Distal Locking Bolts
    const fPt = findPt("Femur" + sideSuf);
    if (fPt && state.surgHardware) {
      const sol = extractPartSolid(m, fPt), mp = sMakeMorphMapper(sol);
      const ctr = sExtractCenterlineY(sol, 16, 0.14, 0.89);
      const headCtr = sFindFemoralHeadCenter(sol, sgnLat);
      const sDir = v3Norm(sV3Sub(ctr[ctr.length-3], ctr[ctr.length-6]));
      ctr[ctr.length-2] = sV3Add(ctr[ctr.length-3], sV3Mul(sDir, 0.022));
      ctr[ctr.length-1] = sV3Add(ctr[ctr.length-3], sV3Mul(sDir, 0.044));
      const rads = ctr.map((_, i) => i === 0 ? 0.0048 : (i >= ctr.length-2 ? 0.0066 : 0.0055));
      const bn = new SurgMeshBuilder(mp, 25);
      bn.addSweptTube(ctr, rads, 14, true, 0.94);
      addComp(bn, "Curved 11 mm Titanium Femoral IM Nail", "Nail", "Ti-6Al-4V (11mm)", 340, 11.0, 118.0);
      const bc = new SurgMeshBuilder(mp, 29);
      bc.addLathe(ctr[ctr.length-1], v3Norm(sV3Sub(ctr[ctr.length-1], ctr[ctr.length-2])),
                  [-0.002, 0.006, 0.008, 0.005], [0.0066, 0.0072, 0.0040, 0.0032], [0.80,0.95,0.60,0.28], 12);
      addComp(bc, "Trochanteric Nail End-Cap", "Screw", "Anodized Ti-6Al-4V", 10, 14.4, 4.2);
      const nBase = ctr[ctr.length-2], nAx = v3Norm(sV3Sub(headCtr, nBase));
      for (let k = 0; k < 2; ++k) {
        const yOff = k === 0 ? -0.0045 : 0.0070;
        const bk = sV3Add(nBase, [0, yOff, 0]);
        const tgt = sV3Sub(sV3Add(headCtr, [0, yOff*0.45, 0]), sV3Mul(nAx, 0.0055));
        const dk = v3Norm(sV3Sub(tgt, bk));
        const pr = sProbeSurface(sol, bk, sV3Mul(dk, -1), 0.022);
        const ent = pr.hit ? sV3Sub(pr.nearP, sV3Mul(dk, 0.0018)) : sV3Sub(bk, sV3Mul(dk, 0.018));
        const sl = Math.max(0.044, Math.min(0.094, sV3Len(sV3Sub(tgt, ent))));
        const sr = k === 0 ? 0.0044 : 0.0029;
        const bs = new SurgMeshBuilder(mp, 28);
        bs.addScrew(ent, dk, sl, sr, sr*1.42, 0.0028, 0.0028, 0.34);
        addComp(bs, k === 0 ? "Cephalomedullary Hip Lag Screw" : "Anti-Rotation Neck Screw", "Screw", "CoCrMo", sl*1000, sr*2000, k===0?18.5:9.2);
      }
      for (let k = 0; k < 2; ++k) {
        const cp = ctr[1 + k], ld = v3Norm([sgnLat, 0, 0.08]);
        const pr = sProbeSurface(sol, cp, ld, 0.042);
        const ent = sV3Add(pr.nearP, sV3Mul(ld, 0.0018)), sl = Math.max(0.032, Math.min(0.068, pr.thick + 0.0042));
        const bs = new SurgMeshBuilder(mp, 29);
        bs.addScrew(ent, sV3Mul(ld, -1), sl, 0.0025, 0.0042, 0.0022, 0.0016, 0.88);
        addComp(bs, `Distal 5.0 mm Locking Bolt #${k+1}`, "Screw", "Anodized Ti-6Al-4V", sl*1000, 5.0, 4.1);
      }
    }
  } else if (proc === 6) {
    // 6. Lateral 12-Hole 4.5 mm Femoral LCP Locking Plate + 8 Zero-Clip Bicortical Screws
    const fPt = findPt("Femur" + sideSuf);
    if (fPt && state.surgHardware) {
      const sol = extractPartSolid(m, fPt), mp = sMakeMorphMapper(sol);
      const ctr = sExtractCenterlineY(sol, 19, 0.25, 0.75), ld = v3Norm([sgnLat, 0, 0.14]);
      const pPts = [], pNrm = [], pThk = [];
      for (const cp of ctr) {
        const pr = sProbeSurface(sol, cp, ld, 0.028);
        pPts.push(pr.nearP); pNrm.push(v3Norm(sV3Add(sV3Mul(pr.nearN, 0.45), sV3Mul(ld, 0.55)))); pThk.push(pr.thick);
      }
      const fStand = 0.0007, fThick = 0.0046, fHw = 0.0086;
      const fFrames = sBuildZeroClipPlateFrames([sol], pPts, pNrm, fHw, 1);
      const bp = new SurgMeshBuilder(mp, 29);
      bp.addConformalPlateFrames(fFrames, fHw, fThick, 12, fStand);
      addComp(bp, "12-Hole 4.5 mm Broad Femoral LCP Plate", "Plate", "Anodized Ti-6Al-4V", sV3Len(sV3Sub(fFrames[18].pos,fFrames[0].pos))*1000, 17.2, 54.0);
      for (const [idx, k] of [1,3,5,7,11,13,15,17].entries()) {
        const up = fFrames[k].up, p = sV3Add(fFrames[k].pos, sV3Mul(up, fStand + fThick + 0.0003));
        const ch = sMeasureFirstSolidChord(sol, p, sV3Mul(up, -1), pThk[k]);
        const sl = Math.max(0.026, Math.min(0.048, ch.totalLen + 0.0012));
        const bs = new SurgMeshBuilder(mp, 25);
        bs.addScrew(p, sV3Mul(up, -1), sl, 0.00225, 0.0038, 0.0018, 0.0016, 0.90);
        addComp(bs, `4.5 mm Bicortical Locking Screw #${idx+1}`, "Screw", "Ti-6Al-4V", sl*1000, 4.5, 3.1);
      }
    }
  } else if (proc === 7) {
    // 7. Suprapatellar Tibial IM Nail + Lateral Fibular 6-Hole 1/3-Tubular Plate
    const tPt = findPt("Tibia" + sideSuf), fPt = findPt("Fibula" + sideSuf);
    if (tPt && state.surgHardware) {
      const solT = extractPartSolid(m, tPt), mpT = sMakeMorphMapper(solT);
      const ctr = sExtractCenterlineY(solT, 14, 0.09, 0.92);
      ctr[ctr.length-2][2] += 0.0045; ctr[ctr.length-1][2] += 0.0095;
      const bn = new SurgMeshBuilder(mpT, 25);
      bn.addSweptTube(ctr, ctr.map((_, i) => i===0?0.0044:(i===ctr.length-1?0.0058:0.0050)), 14, true, 0.94);
      addComp(bn, "10 mm Herzog-Bend Tibial IM Nail", "Nail", "Ti-6Al-4V (10mm)", 315, 10.0, 88.0);
      for (const [li, ki] of [1, 2, ctr.length-3, ctr.length-2].entries()) {
        const sd = (li===0||li===2) ? v3Norm([-sgnLat,0,0.12]) : v3Norm([0.18*sgnLat,0,0.98]);
        const pr = sProbeSurface(solT, ctr[ki], sd, 0.036);
        const ent = sV3Add(pr.nearP, sV3Mul(sd, 0.0018)), sl = Math.max(0.028, Math.min(0.058, pr.thick + 0.0040));
        const bs = new SurgMeshBuilder(mpT, 28);
        bs.addScrew(ent, sV3Mul(sd, -1), sl, 0.0022, 0.0038, 0.0020, 0.0016, 0.88);
        addComp(bs, `Tibial Interlocking Bolt #${li+1}`, "Screw", "CoCrMo (4.5mm)", sl*1000, 4.5, 3.4);
      }
      if (fPt) {
        const solF = extractPartSolid(m, fPt), mpF = sMakeMorphMapper(solF);
        const fc = sExtractCenterlineY(solF, 13, 0.44, 0.80), ld = v3Norm([sgnLat, 0, -0.10]);
        const fp = [], fn = [], ft = [];
        for (const cp of fc) {
          const pr = sProbeSurface(solF, cp, ld, 0.012);
          fp.push(pr.nearP); fn.push(v3Norm(sV3Add(sV3Mul(pr.nearN,0.45), sV3Mul(ld,0.55)))); ft.push(pr.thick);
        }
        const fbStand = 0.0006, fbThick = 0.0022, fbHw = 0.0046;
        const fbFrames = sBuildZeroClipPlateFrames([solF], fp, fn, fbHw, 1);
        const bf = new SurgMeshBuilder(mpF, 29);
        bf.addConformalPlateFrames(fbFrames, fbHw, fbThick, 6, fbStand);
        addComp(bf, "6-Hole Fibular 1/3-Tubular Plate", "Plate", "Anodized Ti-6Al-4V", 110, 9.2, 11.5);
        for (let hi = 0; hi < 6; ++hi) {
          const k = 1 + Math.floor(hi * 10 / 5), up = fbFrames[k].up, p = sV3Add(fbFrames[k].pos, sV3Mul(up, fbStand + fbThick + 0.0002));
          const ch = sMeasureFirstSolidChord(solF, p, sV3Mul(up, -1), ft[k]);
          const sl = Math.max(0.012, Math.min(0.024, ch.totalLen + 0.0008));
          const bs = new SurgMeshBuilder(mpF, 25);
          bs.addScrew(p, sV3Mul(up, -1), sl, 0.00165, 0.0029, 0.0014, 0.0012, 0.88);
          addComp(bs, `Fibular 3.5 mm Screw #${hi+1}`, "Screw", "Ti-6Al-4V", sl*1000, 3.5, 0.9);
        }
      }
    }
  } else if (proc === 8) {
    // 8. Superior Pre-Contoured S-Curved Clavicle LCP Plate + 6 Zero-Clip Screws
    const cPt = findPt("Clavicula" + sideSuf);
    if (cPt && state.surgHardware) {
      const sol = extractPartSolid(m, cPt), mp = sMakeMorphMapper(sol);
      const ctr = sExtractCenterlineX(sol, 15, 0.16, 0.84, !state.surgRight), sd = v3Norm([0, 1, 0.08]);
      const cp = [], cn = [], ct = [];
      for (const pt of ctr) {
        const pr = sProbeSurface(sol, pt, sd, 0.013);
        cp.push(pr.nearP); cn.push(v3Norm(sV3Add(sV3Mul(pr.nearN,0.40), sV3Mul(sd,0.60)))); ct.push(pr.thick);
      }
      const cStand = 0.0006, cThick = 0.0028, cHw = 0.0052;
      const cFrames = sBuildZeroClipPlateFrames([sol], cp, cn, cHw, 2);
      const bp = new SurgMeshBuilder(mp, 29);
      bp.addConformalPlateFrames(cFrames, cHw, cThick, 7, cStand);
      addComp(bp, "Superior S-Curved 7-Hole Clavicle LCP Plate", "Plate", "Anodized Ti-6Al-4V", 98, 10.4, 12.2);
      for (const [hi, k] of [1, 3, 5, 9, 11, 13].entries()) {
        const up = cFrames[k].up, p = sV3Add(cFrames[k].pos, sV3Mul(up, cStand + cThick + 0.0002));
        const ch = sMeasureFirstSolidChord(sol, p, sV3Mul(up, -1), ct[k]);
        const sl = Math.max(0.011, Math.min(0.022, ch.totalLen + 0.0004));
        const bs = new SurgMeshBuilder(mp, 25);
        bs.addScrew(p, sV3Mul(up, -1), sl, 0.00175, 0.0030, 0.0015, 0.0012, 0.88);
        addComp(bs, `Clavicle 3.5 mm Locking Screw #${hi+1}`, "Screw", "Ti-6Al-4V", sl*1000, 3.5, 1.0);
      }
    }
  } else if (proc === 9) {
    // 9. Total Hip Arthroplasty: 45-deg Neck Osteotomy + CoCrMo Stem/Head + PMMA + Porous Ti Cup
    const fPt = findPt("Femur" + sideSuf);
    if (fPt) {
      const sol = extractPartSolid(m, fPt), mp = sMakeMorphMapper(sol);
      const headCtr = sFindFemoralHeadCenter(sol, sgnLat);
      const stemPts = sExtractCenterlineY(sol, 9, 0.56, 0.86);
      const neckBase = stemPts[stemPts.length - 1], neckDir = v3Norm(sV3Sub(headCtr, neckBase));
      const cutOrig = sV3Lerp(neckBase, headCtr, 0.38), cutNorm = v3Norm([-sgnLat*0.72, 0.69, 0.05]);
      const fNeck = (x, y, z) => (x-cutOrig[0])*cutNorm[0] + (y-cutOrig[1])*cutNorm[1] + (z-cutOrig[2])*cutNorm[2];
      const kept = clipSolidJs(sol, fNeck, cutNorm, true, 5, false);
      replacedParts.add(fPt.name); clippedSolids.push(kept); ++resected;
      const medPt = findPt(fPt.name + "_MedullaryCanal");
      if (medPt) replacedParts.add(medPt.name);
      const labPt = findPt("LabrumAcetabulare" + sideSuf);
      if (labPt) replacedParts.add(labPt.name);
      if (state.surgHardware) {
        const bst = new SurgMeshBuilder(mp, 28);
        bst.addSweptTube(stemPts, stemPts.map((_, i) => 0.0044 + 0.0046*(i/(stemPts.length-1))), 14, true, 0.96);
        bst.addLathe(cutOrig, cutNorm, [-0.003, 0.002, 0.003], [0.0118, 0.0118, 0.0068], [0.80,0.96,0.92], 14);
        bst.addSweptTube([neckBase, cutOrig, sV3Sub(headCtr, sV3Mul(neckDir, 0.006))], [0.0076,0.0068,0.0060], 14, true, 0.97);
        bst.addSphere(headCtr, 0.0160, 14, 22, 0.98);
        addComp(bst, "CoCrMo Tapered Femoral Stem & 32 mm Head", "Prosthesis", "CoCrMo (ASTM F1537)", 155, 32.0, 148.0);
        const bcm = new SurgMeshBuilder(mp, 31);
        bcm.addSweptTube(stemPts, stemPts.map((_, i) => 0.0062 + 0.0052*(i/(stemPts.length-1))), 12, true, 0.85);
        addComp(bcm, "BaSO4 Radiopaque PMMA Cement Mantle", "Cement", "PMMA (~1600 HU)", 135, 22.0, 26.0);
        const pelPt = findPt("Pelvis" + sideSuf);
        const solPel = pelPt ? extractPartSolid(m, pelPt) : null;
        const mpCup = solPel ? sMakeMorphMapper(solPel) : mp;
        const bcup = new SurgMeshBuilder(mpCup, 25);
        bcup.addCup(headCtr, v3Norm([sgnLat*0.68, -0.68, 0.27]), 0.0172, 0.0235, 10, 20);
        addComp(bcup, "Porous Ti-6Al-4V Acetabular Cup (47 mm)", "Prosthesis", "Porous Ti-6Al-4V", 23.5, 47.0, 52.0);
        const safeDirs = [v3Norm([-sgnLat*0.10, 0.90, -0.42]), v3Norm([-sgnLat*0.04, 0.83, -0.55])];
        for (let k = 0; k < 2; ++k) {
          const sd = safeDirs[k];
          const bp = sV3Add(headCtr, sV3Mul(sd, 0.0175));
          let sl = 0.025;
          if (solPel) {
            const ch = sMeasureFirstSolidChord(solPel, bp, sd, 0.024);
            if (ch.hit) sl = Math.max(0.016, Math.min(0.028, ch.totalLen - 0.0035));
          }
          const bs = new SurgMeshBuilder(mpCup, 29);
          bs.addScrew(bp, sd, sl, 0.00325, 0.0048, 0.0022, 0.0024, 0.84);
          addComp(bs, `Acetabular Dome Screw #${k+1}`, "Screw", "Anodized Ti (6.5mm Safe-Quad)", sl*1000, 6.5, 4.4);
        }
      }
    }
  } else if (proc === 10) {
    // 10. Transfemoral Amputation + Complete Distal Leg Removal + OPRA Osseointegrated Fixture
    const fPt = findPt("Femur" + sideSuf);
    if (fPt) {
      const sol = extractPartSolid(m, fPt), bb = sArrBBox(sol.posF), mp = sMakeMorphMapper(sol);
      const yCut = bb.mn[1] + 0.34*bb.span[1];
      const sCtr = sExtractCenterlineY(sol, 8, 0.34, 0.62);
      const kept = clipSolidJs(sol, (x, y, z) => y - yCut, [0, 1, 0], false, 5, false);
      replacedParts.add(fPt.name); clippedSolids.push(kept); ++resected;
      const medPt = findPt(fPt.name + "_MedullaryCanal");
      if (medPt) replacedParts.add(medPt.name);
      const labPt = findPt("LabrumAcetabulare" + sideSuf);
      if (labPt) replacedParts.add(labPt.name);
      for (const p of parts) {
        if (sIsDistalLegPart(p.name, state.surgRight)) { replacedParts.add(p.name); ++resected; }
      }
      if (state.surgHardware) {
        const ex = sCtr[0], upAx = v3Norm(sV3Sub(sCtr[sCtr.length-1], ex)), dnAx = sV3Mul(upAx, -1);
        const bf = new SurgMeshBuilder(mp, 25);
        bf.addScrew(sV3Sub(ex, sV3Mul(upAx, 0.002)), upAx, 0.095, 0.0086, 0.0112, 0.0045, 0.0032, 0.90, false, 14);
        addComp(bf, "OPRA Ti-6Al-4V Threaded Intramedullary Fixture", "Prosthesis", "Ti-6Al-4V (18x95mm)", 95, 17.2, 76.0);
        const bc = new SurgMeshBuilder(mp, 29);
        bc.addLathe(ex, dnAx, [-0.002, 0, 0.008, 0.012], [0.0120, 0.0145, 0.0145, 0.0095], [0.76,0.94,0.94,0.82], 16);
        addComp(bc, "Anodized Ti Osteotomy Sealing Collar", "Prosthesis", "Anodized Ti-6Al-4V", 14, 29.0, 18.0);
        const ba = new SurgMeshBuilder(mp, 28);
        ba.addLathe(sV3Add(ex, sV3Mul(dnAx, 0.011)), dnAx, [0,0.036,0.044,0.068,0.072,0.076],
                    [0.0088,0.0082,0.0108,0.0108,0.0065,0], [0.92,0.97,0.95,0.95,0.85,0.80], 16);
        addComp(ba, "CoCrMo Percutaneous Prosthetic Abutment", "Prosthesis", "CoCrMo (ASTM F1537)", 76, 21.6, 64.0);
      }
    }
  } else if (proc === 11) {
    // 11. Partial 5th Rib Costectomy + Optional MatrixRIB Bridging Splint
    const rPt = findPt("Rib5" + sideSuf);
    if (rPt) {
      const sol = extractPartSolid(m, rPt), bb = sArrBBox(sol.posF), mp = sMakeMorphMapper(sol);
      const cCtr = [sgnLat < 0 ? bb.mn[0]+0.16*bb.span[0] : bb.mx[0]-0.16*bb.span[0], bb.mn[1]+0.46*bb.span[1], bb.mn[2]+0.56*bb.span[2]];
      const cTang = v3Norm([-sgnLat*0.36, -0.26, 0.90]), gR = 0.031;
      const pStub = clipSolidJs(sol, (x,y,z) => (x-cCtr[0])*cTang[0]+(y-cCtr[1])*cTang[1]+(z-cCtr[2])*cTang[2]+gR, cTang, true, 17, false);
      const aStub = clipSolidJs(sol, (x,y,z) => (x-cCtr[0])*cTang[0]+(y-cCtr[1])*cTang[1]+(z-cCtr[2])*cTang[2]-gR, cTang, false, 17, false);
      replacedParts.add(rPt.name); clippedSolids.push(pStub, aStub); ++resected;
      if (state.surgHardware) {
        const hub = [bb.ctr[0] - sgnLat*0.35*bb.span[0], bb.ctr[1], bb.ctr[2]];
        const sp = [], sn = [];
        for (let i = 0; i < 15; ++i) {
          const ap = sV3Add(cCtr, sV3Mul(cTang, -0.066 + 0.132*(i/14)));
          const od = v3Norm([ap[0]-hub[0], 0.06*(ap[1]-hub[1]), ap[2]-hub[2]]);
          const pr = sProbeSurface(sol, sV3Sub(ap, sV3Mul(od, 0.014)), od, 0.008);
          sp.push(pr.nearP); sn.push(v3Norm(sV3Add(sV3Mul(pr.nearN,0.5), sV3Mul(od,0.5))));
        }
        const rStand = 0.0007, rThick = 0.0018, rHw = 0.0042;
        const rFrames = sBuildZeroClipPlateFrames([sol], sp, sn, rHw, 2);
        const bp = new SurgMeshBuilder(mp, 29);
        bp.addConformalPlateFrames(rFrames, rHw, rThick, 8, rStand);
        addComp(bp, "MatrixRIB Titanium Bridging Splint", "Plate", "Anodized Ti-6Al-4V", 132, 8.4, 8.4);
        for (const [hi, k] of [1, 2, 3, 11, 12, 13].entries()) {
          const up = rFrames[k].up, p = sV3Add(rFrames[k].pos, sV3Mul(up, rStand + rThick + 0.0002));
          const stubSol = hi < 3 ? pStub : aStub;
          const ch = sMeasureFirstSolidChord(stubSol, p, sV3Mul(up, -1), 0.0052);
          const sl = Math.max(0.0046, Math.min(0.0072, ch.totalLen - 0.0006));
          const bs = new SurgMeshBuilder(mp, 25);
          bs.addScrew(p, sV3Mul(up, -1), sl, 0.00145, 0.0024, 0.0011, 0.0010, 0.88, false, 10);
          addComp(bs, `Rib Locking Screw #${hi+1}`, "Screw", "Ti-6Al-4V (2.9mm Flush)", sl*1000, 2.9, 0.5);
        }
      }
    }
  }

  // Pack all resected bone solids + surgical hardware builders into one skinned GPU VAO
  let totV = 0, totI = 0;
  for (const cs of clippedSolids) { totV += cs.posF.length / 3; totI += cs.idx.length; }
  for (const b of builders) { totV += b.posF.length / 3; totI += b.idx.length; }
  if (totV === 0 || totI === 0) {
    const sc = { key: cacheKey, vao: null, vbos: [], ibo: null, numIndices: 0, replacedParts, comps, screws, plates, rods, cages, resected, massG };
    state.surgeryCache = sc;
    return sc;
  }

  const posF = new Float32Array(totV*3), normF = new Float32Array(totV*3);
  const posM = new Float32Array(totV*3), normM = new Float32Array(totV*3);
  const posA = new Float32Array(totV*3);
  const matA = new Float32Array(totV), aoA = new Float32Array(totV), jidA = new Float32Array(totV);
  const idxs = new Uint32Array(totI);
  let vOff = 0, iOff = 0;

  for (const s of clippedSolids) {
    const nv = s.posF.length / 3, ni = s.idx.length;
    if (nv === 0 || ni === 0) continue;
    const nF = new Float32Array(nv*3), nM = new Float32Array(nv*3);
    for (let t = 0; t + 2 < ni; t += 3) {
      const a = s.idx[t], b = s.idx[t+1], c = s.idx[t+2];
      const acc = (pArr, nArr) => {
        const ux = pArr[b*3]-pArr[a*3], uy = pArr[b*3+1]-pArr[a*3+1], uz = pArr[b*3+2]-pArr[a*3+2];
        const vx = pArr[c*3]-pArr[a*3], vy = pArr[c*3+1]-pArr[a*3+1], vz = pArr[c*3+2]-pArr[a*3+2];
        const nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
        for (const k of [a, b, c]) { nArr[k*3]+=nx; nArr[k*3+1]+=ny; nArr[k*3+2]+=nz; }
      };
      acc(s.posF, nF); acc(s.posM, nM);
    }
    for (let i = 0; i < nv; ++i) {
      const lF = Math.hypot(nF[i*3], nF[i*3+1], nF[i*3+2]) || 1;
      const lM = Math.hypot(nM[i*3], nM[i*3+1], nM[i*3+2]) || 1;
      nF[i*3]/=lF; nF[i*3+1]/=lF; nF[i*3+2]/=lF;
      nM[i*3]/=lM; nM[i*3+1]/=lM; nM[i*3+2]/=lM;
    }
    const vMat = new Uint8Array(nv);
    for (let t = 0; t + 2 < ni; t += 3) {
      const tg = s.tag[t/3] || 0;
      if (tg > 0) { vMat[s.idx[t]] = tg; vMat[s.idx[t+1]] = tg; vMat[s.idx[t+2]] = tg; }
    }
    for (let i = 0; i < nv; ++i) {
      const d = vOff + i;
      posF[d*3]=s.posF[i*3]; posF[d*3+1]=s.posF[i*3+1]; posF[d*3+2]=s.posF[i*3+2];
      posM[d*3]=s.posM[i*3]; posM[d*3+1]=s.posM[i*3+1]; posM[d*3+2]=s.posM[i*3+2];
      posA[d*3]=s.posA[i*3]; posA[d*3+1]=s.posA[i*3+1]; posA[d*3+2]=s.posA[i*3+2];
      normF[d*3]=nF[i*3]; normF[d*3+1]=nF[i*3+1]; normF[d*3+2]=nF[i*3+2];
      normM[d*3]=nM[i*3]; normM[d*3+1]=nM[i*3+1]; normM[d*3+2]=nM[i*3+2];
      matA[d] = vMat[i]; aoA[d] = s.ao[i]; jidA[d] = s.jid[i];
    }
    for (let t = 0; t < ni; ++t) idxs[iOff + t] = vOff + s.idx[t];
    vOff += nv; iOff += ni;
  }

  for (const b of builders) {
    const nv = b.posF.length / 3, ni = b.idx.length;
    posF.set(b.posF, vOff*3); normF.set(b.normF, vOff*3);
    posM.set(b.posM, vOff*3); normM.set(b.normM, vOff*3);
    posA.set(b.posA, vOff*3);
    matA.set(b.mat, vOff); aoA.set(b.ao, vOff); jidA.set(b.jids, vOff);
    for (let t = 0; t < ni; ++t) idxs[iOff + t] = vOff + b.idx[t];
    vOff += nv; iOff += ni;
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbos = [];
  const mkBuf = (locIdx, arr, sz) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(locIdx); gl.vertexAttribPointer(locIdx, sz, gl.FLOAT, false, 0, 0);
    vbos.push(b);
  };
  mkBuf(0, posF, 3); mkBuf(1, normF, 3); mkBuf(2, posM, 3); mkBuf(3, normM, 3);
  mkBuf(4, posA, 3); mkBuf(5, matA, 1);  mkBuf(6, aoA, 1);  mkBuf(7, jidA, 1);
  const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxs, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  const sc = { key: cacheKey, vao, vbos, ibo, numIndices: totI, replacedParts, comps, screws, plates, rods, cages, resected, massG };
  state.surgeryCache = sc;
  return sc;
}

function renderSurgeryTab() {
  const el = document.getElementById("tab-surgery");
  if (!el) return;
  const m = state.activeMesh || state.meshCache.get(state.currentMeshKey);
  const sc = getActiveSurgeryCache(m);
  const cat = SURGERY_CATALOG.find(c => c.id === state.surgProc) || SURGERY_CATALOG[0];
  const opts = SURGERY_CATALOG.map(c =>
    `<option value="${c.id}" ${c.id === state.surgProc ? "selected" : ""}>${c.name}</option>`
  ).join("");
  const needsSwitch = state.surgProc !== 0 && (!sc || (sc.comps.length === 0 && sc.resected === 0));

  let compHtml = "";
  if (sc && sc.comps.length > 0) {
    compHtml = sc.comps.slice(0, 28).map(cp => `
      <div style="padding:4px 7px;border-radius:5px;border:1px solid rgba(255,255,255,0.07);background:rgba(255,255,255,0.025);margin-bottom:3px;font-size:10.5px">
        <div style="display:flex;justify-content:space-between;color:#eef5ff;font-weight:600">
          <span>${cp.name}</span><span style="color:#60a5fa">${cp.cat}</span>
        </div>
        <div style="color:var(--muted);font-size:9.8px;margin-top:1px">${cp.alloy} &middot; ${cp.lenMm}&times;${cp.diaMm} mm &middot; ${cp.g.toFixed(1)} g</div>
      </div>`).join("");
  }

  el.innerHTML = `
    <div class="sec">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <h3 style="margin:0">Bone Surgery &amp; ORIF</h3>
        <button id="btn-surg-xray" style="padding:3px 8px;font-size:10.5px;border-radius:5px;border:1px solid var(--border);background:${state.renderMode===1?"rgba(82,183,255,0.22)":"var(--card)"};color:var(--text);cursor:pointer">${state.renderMode===1?"Studio PBR":"68 kVp X-Ray"}</button>
      </div>
      <select id="sel-surg-proc" style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:11.5px;margin-bottom:8px">${opts}</select>
      <div style="display:flex;gap:6px;margin-bottom:8px">
        <button id="btn-surg-iso" style="flex:1;padding:5px;font-size:10.5px;border-radius:6px;border:1px solid var(--accent);background:rgba(82,183,255,0.14);color:#dff2ff;cursor:pointer" ${state.surgProc===0?"disabled":""}>Focus Surgical Site</button>
        <button id="btn-surg-full" style="flex:1;padding:5px;font-size:10.5px;border-radius:6px;border:1px solid var(--border);background:var(--card);color:var(--text);cursor:pointer">Full Skeleton</button>
      </div>
      ${needsSwitch ? `<div style="padding:6px 8px;border-radius:6px;background:rgba(255,184,77,0.12);border:1px solid #ffb84d66;font-size:10.5px;color:#ffdca0;margin-bottom:8px">Current view (<b>${m ? m.key : ""}</b>) does not contain this surgical target. Click <b>Focus Surgical Site</b> or <b>Full Skeleton</b>.</div>` : ""}
      <label style="font-size:11px;display:flex;align-items:center;gap:6px;cursor:pointer;margin-bottom:5px">
        <input type="checkbox" id="chk-surg-hw" ${state.surgHardware ? "checked" : ""}/> Implant Hardware Installed (Ti / CoCrMo / PEEK / PMMA)
      </label>
      ${cat.pairFrac > 0 ? `
      <label style="font-size:11px;display:flex;align-items:center;gap:6px;cursor:pointer;margin-bottom:5px">
        <input type="checkbox" id="chk-surg-pfrac" ${state.surgPairFrac ? "checked" : ""}/> Show Hairline-Reduced Fracture Beneath Hardware
      </label>
      <label style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px"><span>Reduction Gap (Hairline &rarr; Exploded)</span><b>${Math.round(state.surgGap*100)}%</b></label>
      <input id="rng-surg-gap" type="range" min="0" max="0.35" step="0.01" value="${state.surgGap}" style="width:100%;margin-bottom:6px"/>` : ""}
      <div style="display:flex;gap:6px;margin-top:4px">
        <button id="btn-surg-side-r" style="flex:1;padding:4px;font-size:10.5px;border-radius:5px;border:1px solid ${state.surgRight?"#38bdf8":"var(--border)"};background:${state.surgRight?"rgba(56,189,248,0.18)":"var(--card)"};color:var(--text);cursor:pointer">Right Side</button>
        <button id="btn-surg-side-l" style="flex:1;padding:4px;font-size:10.5px;border-radius:5px;border:1px solid ${!state.surgRight?"#38bdf8":"var(--border)"};background:${!state.surgRight?"rgba(56,189,248,0.18)":"var(--card)"};color:var(--text);cursor:pointer">Left Side</button>
      </div>
    </div>
    ${state.surgProc !== 0 ? `
    <div class="sec" style="border-color:#38bdf866;background:rgba(14,22,36,0.88)">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span style="font-size:10.5px;font-weight:700;color:#60a5fa">${cat.cpt}</span>
        <span style="font-size:10px;padding:1px 6px;border-radius:4px;background:rgba(56,189,248,0.18);color:#bae6fd">${sc ? sc.massG.toFixed(0) : 0} g hardware</span>
      </div>
      <div style="font-size:10px;color:#93c5fd;margin-top:3px">Approach: ${cat.approach}</div>
      <p style="font-size:10.5px;color:#d8e6f6;margin:5px 0 6px;line-height:1.35">${cat.desc}</p>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10.5px;color:var(--muted)">
        <div>Screws: <b style="color:#fff">${sc ? sc.screws : 0}</b></div>
        <div>Plates / Mesh: <b style="color:#60a5fa">${sc ? sc.plates : 0}</b></div>
        <div>Rods / IM Nails: <b style="color:#e2e8f0">${sc ? sc.rods : 0}</b></div>
        <div>Resected Bones: <b style="color:#ffb84d">${sc ? sc.resected : 0}</b></div>
      </div>
    </div>
    <div class="sec" style="flex:1;min-height:140px;overflow-y:auto">
      <div style="font-size:10.5px;color:var(--muted);margin-bottom:6px">Implanted Hardware Inventory (${sc ? sc.comps.length : 0} parts)</div>
      ${compHtml || `<div style="font-size:11px;color:var(--muted)">${state.surgHardware ? "Select matching surgical target view." : "Pure bone resection / osteotomy mode (hardware removed)."}</div>`}
    </div>` : ""}`;

  el.querySelector("#sel-surg-proc").addEventListener("change", e => {
    state.surgProc = parseInt(e.target.value, 10);
    applySurgerySelection(state.surgProc);
    const selC = SURGERY_CATALOG.find(c => c.id === state.surgProc);
    if (selC && state.surgProc !== 0) {
      selectMeshKey(selC.region, { name: selC.name });
      if (selC.id === 1) { state.targetYaw = 0.30; state.targetPitch = 0.34; state.targetDist = 2.35; }
      else if (selC.id === 2) { state.targetYaw = 2.52; state.targetPitch = 0.22; state.targetDist = 0.85; }
      else if (selC.id === 3) { state.targetYaw = 2.68; state.targetPitch = 0.48; state.targetDist = 2.25; }
      else if (selC.id === 4) { state.targetYaw = -1.08; state.targetPitch = 0.45; state.targetDist = 2.25; }
      else if (selC.id === 6) { state.targetYaw = -1.02; state.targetPitch = 0.10; state.targetDist = 1.75; }
      else if (selC.id === 10) { state.targetYaw = -0.42; state.targetPitch = 0.12; state.targetDist = 2.65; }
      else { state.targetYaw = -0.35; state.targetPitch = 0.14; state.targetDist = 2.35; }
    }
    renderSurgeryTab();
  });
  const xBtn = el.querySelector("#btn-surg-xray");
  if (xBtn) xBtn.addEventListener("click", () => {
    state.renderMode = (state.renderMode === 1) ? 0 : 1;
    document.querySelectorAll("#mode-toggle button").forEach(b => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === state.renderMode));
    renderSurgeryTab();
  });
  const isoBtn = el.querySelector("#btn-surg-iso");
  if (isoBtn && cat.id !== 0) isoBtn.addEventListener("click", () => { selectMeshKey(cat.region, { name: cat.name }); renderSurgeryTab(); });
  const fullBtn = el.querySelector("#btn-surg-full");
  if (fullBtn) fullBtn.addEventListener("click", () => { selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" }); renderSurgeryTab(); });
  const hwChk = el.querySelector("#chk-surg-hw");
  if (hwChk) hwChk.addEventListener("change", e => { state.surgHardware = e.target.checked; renderSurgeryTab(); });
  const pfChk = el.querySelector("#chk-surg-pfrac");
  if (pfChk) pfChk.addEventListener("change", e => { state.surgPairFrac = e.target.checked; applySurgerySelection(state.surgProc); renderSurgeryTab(); });
  const gapRng = el.querySelector("#rng-surg-gap");
  if (gapRng) gapRng.addEventListener("input", e => {
    state.surgGap = parseFloat(e.target.value);
    state.fracDisp = state.surgGap;
    const fc2 = getActiveFractureCache(state.activeMesh || state.meshCache.get(state.currentMeshKey));
    if (fc2) updateFractureDisplacement(fc2, state.fracDisp, state.fracClosed);
    const bLbl = gapRng.previousElementSibling && gapRng.previousElementSibling.querySelector("b");
    if (bLbl) bLbl.textContent = `${Math.round(state.surgGap * 100)}%`;
  });
  const rBtn = el.querySelector("#btn-surg-side-r");
  if (rBtn) rBtn.addEventListener("click", () => { state.surgRight = true; renderSurgeryTab(); });
  const lBtn = el.querySelector("#btn-surg-side-l");
  if (lBtn) lBtn.addEventListener("click", () => { state.surgRight = false; renderSurgeryTab(); });
}

const ENTHESIS_REGIONS = [
  "Cranium & Mandible", "Cervical Spine", "Thoracic Spine", "Lumbar Spine",
  "Sacrum & Coccyx", "Thoracic Cage", "Shoulder Girdle", "Arm & Forearm",
  "Hand", "Pelvis", "Thigh & Leg", "Foot",
];
const ENTHESIS_KINDS = [
  { name: "Muscle Origin",       short: "Origin",     col: "#ff6b6b" },
  { name: "Muscle Insertion",    short: "Insertion",  col: "#ffb84d" },
  { name: "Ligament",            short: "Ligament",   col: "#38e0c4" },
  { name: "Aponeurosis / Fascia",short: "Fascia",     col: "#c084fc" },
  { name: "Joint Capsule",       short: "Capsule",    col: "#60a5fa" },
  { name: "Tendon Groove",       short: "Groove",     col: "#f472b6" },
];
const ENTHESIS_HIST = [
  "Fibrocartilaginous (4-zone tidemark)",
  "Fibrous Periosteal (Sharpey fibers)",
  "Osteofibrous Tendon Pulley",
];
const ENTHESIS_MORPH = [
  "Tuberosity", "Tubercle", "Crest / Ridge", "Periosteal Line",
  "Epicondyle / Process", "Fossa / Impression", "Sulcus / Groove",
];

function getMeshPartCenters(m) {
  if (!m) return new Map();
  if (m.partCenters) return m.partCenters;
  const map = new Map();
  const calcBoxC = (arr, vStart, vCount) => {
    let mnx=1e9, mny=1e9, mnz=1e9, mxx=-1e9, mxy=-1e9, mxz=-1e9;
    for (let i = vStart; i < vStart + vCount; ++i) {
      const x = arr[i*3], y = arr[i*3+1], z = arr[i*3+2];
      if (x < mnx) mnx = x; if (x > mxx) mxx = x;
      if (y < mny) mny = y; if (y > mxy) mxy = y;
      if (z < mnz) mnz = z; if (z > mxz) mxz = z;
    }
    return [0.5*(mnx+mxx), 0.5*(mny+mxy), 0.5*(mnz+mxz)];
  };
  for (const pt of (m.parts || [])) {
    if (pt.vCount > 0 && !map.has(pt.name)) {
      map.set(pt.name, {
        cf: calcBoxC(m.posF, pt.vStart, pt.vCount),
        cm: calcBoxC(m.posM, pt.vStart, pt.vCount),
        ca: calcBoxC(m.posAge, pt.vStart, pt.vCount),
      });
    }
  }
  m.partCenters = map;
  return map;
}

function getFilteredEntheses(m) {
  if (!state.enthesisAtlas || !state.enthesisAtlas.sites) return [];
  const sites = state.enthesisAtlas.sites;
  const isFull = !m || m.key === "FullSkeleton206";
  const partMap = isFull ? null : getMeshPartCenters(m);
  const q = (state.enthesisSearch || "").trim().toLowerCase();
  const out = [];
  for (let i = 0; i < sites.length; ++i) {
    const s = sites[i];
    if (!isFull && partMap && !partMap.has(s.bone)) continue;
    if (state.hiddenParts.has(s.bone)) continue;
    if (state.enthesisRegion >= 0 && s.reg !== state.enthesisRegion) continue;
    if (state.enthesisKind >= 0 && s.kind !== state.enthesisKind) continue;
    if (q) {
      const hay = `${s.name} ${s.latin} ${s.att} ${s.bone} ${s.ta2}`.toLowerCase();
      if (!hay.includes(q)) continue;
    }
    out.push(s);
  }
  return out;
}

function computeEnthesisMeshPos(s, m, sxm, ageM, rigData) {
  let lx = s.pf[0]*(1-sxm) + s.pm[0]*sxm + (s.pa[0]-s.pf[0])*ageM;
  let ly = s.pf[1]*(1-sxm) + s.pm[1]*sxm + (s.pa[1]-s.pf[1])*ageM;
  let lz = s.pf[2]*(1-sxm) + s.pm[2]*sxm + (s.pa[2]-s.pf[2])*ageM;
  if (m && m.key !== "FullSkeleton206") {
    const pc = getMeshPartCenters(m).get(s.bone);
    const bc = state.enthesisAtlas.bone_centers && state.enthesisAtlas.bone_centers[s.bone];
    if (pc && bc) {
      const refX = bc[0][0]*(1-sxm) + bc[1][0]*sxm + (bc[2][0]-bc[0][0])*ageM;
      const refY = bc[0][1]*(1-sxm) + bc[1][1]*sxm + (bc[2][1]-bc[0][1])*ageM;
      const refZ = bc[0][2]*(1-sxm) + bc[1][2]*sxm + (bc[2][2]-bc[0][2])*ageM;
      const curX = pc.cf[0]*(1-sxm) + pc.cm[0]*sxm + (pc.ca[0]-pc.cf[0])*ageM;
      const curY = pc.cf[1]*(1-sxm) + pc.cm[1]*sxm + (pc.ca[1]-pc.cf[1])*ageM;
      const curZ = pc.cf[2]*(1-sxm) + pc.cm[2]*sxm + (pc.ca[2]-pc.cf[2])*ageM;
      lx += (curX - refX); ly += (curY - refY); lz += (curZ - refZ);
    }
  }
  let p = [lx, ly, lz];
  if (m && m.rigged && rigData && rigData.mats && rigData.mats[s.jid]) {
    p = transformPt(rigData.mats[s.jid], p);
  }
  return p;
}

function focusCameraOnEnthesis(s) {
  const m = state.meshCache.get(state.currentMeshKey);
  if (!m || !state.lastModel) return;
  const ageM = Math.max(0, Math.min(1, (state.ageYears - 28.0) / 54.0));
  const mp = computeEnthesisMeshPos(s, m, state.sexMorph, ageM, state.lastRigData);
  const wp = transformPt(state.lastModel, mp);
  state.targetPanX = wp[0];
  state.targetPanY = wp[1];
  state.targetPanZ = wp[2];
  const isFull = (m.key === "FullSkeleton206");
  state.targetDist = isFull ? 0.85 : 1.55;
  if (s.nf) {
    const ny = Math.atan2(s.nf[0], s.nf[2]);
    if (isFinite(ny)) state.targetYaw = ny;
    state.targetPitch = Math.max(-0.55, Math.min(0.65, Math.asin(Math.max(-0.8, Math.min(0.8, s.nf[1]))) * 0.65 + 0.10));
  }
}

function renderEnthesisTab() {
  const el = document.getElementById("tab-enthesis");
  if (!el) return;
  if (!state.enthesisAtlas || !state.enthesisAtlas.sites) {
    el.innerHTML = `<div class="sec"><p style="font-size:11px;color:var(--muted)">Enthesis atlas not loaded yet. Run bs_osteology_exporter to generate entheses_atlas.json.</p></div>`;
    return;
  }
  const m = state.meshCache.get(state.currentMeshKey);
  const filtered = getFilteredEntheses(m);
  const sel = state.enthesisAtlas.sites.find(s => s.id === state.selectedEnthesisId) || null;
  const regOpts = `<option value="-1" ${state.enthesisRegion === -1 ? "selected" : ""}>All 12 Regions (${state.enthesisAtlas.count})</option>` +
    ENTHESIS_REGIONS.map((rn, idx) => `<option value="${idx}" ${state.enthesisRegion === idx ? "selected" : ""}>${rn}</option>`).join("");
  const kindBtns = `<button class="chip ${state.enthesisKind === -1 ? "active" : ""}" data-ek="-1">All</button>` +
    ENTHESIS_KINDS.map((k, idx) => `<button class="chip ${state.enthesisKind === idx ? "active" : ""}" data-ek="${idx}" style="border-color:${k.col}55"><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${k.col};margin-right:4px"></span>${k.short}</button>`).join("");

  let selCard = "";
  if (sel) {
    const k = ENTHESIS_KINDS[sel.kind] || ENTHESIS_KINDS[0];
    const wolffMult = (state.sexMorph > 0.5 ? 1.16 : 0.94) * (state.ageYears > 55 && sel.hist === 0 && sel.load >= 1100 ? (1.0 + 0.34 * Math.min(1, (state.ageYears - 55) / 35)) : 1.0);
    const effLoad = Math.round(sel.load * wolffMult);
    selCard = `
      <div class="sec" style="border-color:${k.col}88;background:rgba(16,24,38,0.85)">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
          <span style="font-size:10px;font-weight:700;color:${k.col};text-transform:uppercase">${k.name} · ${sel.ta2}</span>
          <button id="btn-ent-focus" style="padding:2px 7px;font-size:10px;border-radius:4px;border:1px solid var(--border);background:var(--card);color:var(--text);cursor:pointer">Focus 3D</button>
        </div>
        <div style="font-size:13px;font-weight:700;color:#fff;margin-top:3px">${sel.name}</div>
        <div style="font-size:11px;font-style:italic;color:var(--accent);margin-bottom:6px">${sel.latin}</div>
        <div style="font-size:11px;color:#dbe7f7;line-height:1.4;margin-bottom:6px"><b>Attaches:</b> ${sel.att}</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10.5px;color:var(--muted)">
          <div>Bone: <b style="color:var(--text)">${sel.bone}</b></div>
          <div>Morphology: <b style="color:var(--text)">${ENTHESIS_MORPH[sel.morph] || ""}</b></div>
          <div>Footprint: <b style="color:var(--text)">${sel.area} mm&sup2;</b></div>
          <div>Peak Load: <b style="color:#ffb84d">${effLoad} N</b></div>
        </div>
        <div style="font-size:10px;color:var(--muted);margin-top:4px">Histology: <span style="color:#bfe3ff">${ENTHESIS_HIST[sel.hist] || ""}</span></div>
      </div>`;
  }

  const shown = filtered.slice(0, 80);
  const listHtml = shown.map(s => {
    const k = ENTHESIS_KINDS[s.kind] || ENTHESIS_KINDS[0];
    const active = (s.id === state.selectedEnthesisId);
    return `<div class="ent-row" data-eid="${s.id}" style="padding:5px 7px;border-radius:6px;cursor:pointer;border:1px solid ${active ? k.col : "rgba(255,255,255,0.06)"};background:${active ? "rgba(82,183,255,0.14)" : "rgba(255,255,255,0.02)"};margin-bottom:4px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
        <span style="font-size:11px;font-weight:600;color:#eef4fc"><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${k.col};margin-right:5px"></span>${s.name}</span>
        <span style="font-size:9.5px;color:var(--muted)">${s.bone}</span>
      </div>
      <div style="font-size:10px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:1px">${s.att}</div>
    </div>`;
  }).join("");

  el.innerHTML = `
    <div class="sec">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <h3 style="margin:0">TA2 Enthesis Atlas (${state.enthesisAtlas.count})</h3>
        <label style="font-size:11px;display:flex;align-items:center;gap:4px;cursor:pointer;color:var(--text)">
          <input type="checkbox" id="chk-ent-pins" ${state.showEnthesisPins ? "checked" : ""}/> 3D Pins
        </label>
      </div>
      <p style="font-size:10.5px;color:var(--muted);margin:0 0 8px;line-height:1.35">
        Wolff's-Law cortical muscle/ligament attachment reliefs sculpted directly on 174 CT bones. Click any 3D pin or search by muscle/ligament below.
      </p>
      <input id="inp-ent-search" type="text" placeholder="Search muscle, ligament, TA2 (e.g. gluteus, ACL, achilles)..." value="${(state.enthesisSearch || "").replace(/"/g, "&quot;")}" style="width:100%;box-sizing:border-box;padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:11px;margin-bottom:6px"/>
      <select id="sel-ent-reg" style="width:100%;padding:5px 7px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:11px;margin-bottom:6px">${regOpts}</select>
      <div style="display:flex;flex-wrap:wrap;gap:4px">${kindBtns}</div>
    </div>
    ${selCard}
    <div class="sec" style="flex:1;min-height:180px;overflow-y:auto">
      <div style="font-size:10.5px;color:var(--muted);margin-bottom:6px">Showing ${shown.length} of ${filtered.length} matching sites on <b>${m ? m.key : "FullSkeleton206"}</b></div>
      ${listHtml || `<div style="font-size:11px;color:var(--muted)">No matching enthesis sites on current bone view. Switch to FullSkeleton206 or clear filters.</div>`}
    </div>`;

  const chk = el.querySelector("#chk-ent-pins");
  if (chk) chk.addEventListener("change", e => { state.showEnthesisPins = e.target.checked; });
  const inp = el.querySelector("#inp-ent-search");
  if (inp) inp.addEventListener("input", e => {
    state.enthesisSearch = e.target.value;
    const pos = e.target.selectionStart;
    renderEnthesisTab();
    const inp2 = document.getElementById("inp-ent-search");
    if (inp2) { inp2.focus(); try { inp2.setSelectionRange(pos, pos); } catch (_) {} }
  });
  const rSel = el.querySelector("#sel-ent-reg");
  if (rSel) rSel.addEventListener("change", e => { state.enthesisRegion = parseInt(e.target.value, 10); renderEnthesisTab(); });
  el.querySelectorAll("[data-ek]").forEach(btn => btn.addEventListener("click", () => {
    state.enthesisKind = parseInt(btn.dataset.ek, 10);
    renderEnthesisTab();
  }));
  const fBtn = el.querySelector("#btn-ent-focus");
  if (fBtn && sel) fBtn.addEventListener("click", () => focusCameraOnEnthesis(sel));
  el.querySelectorAll(".ent-row").forEach(row => row.addEventListener("click", () => {
    const id = parseInt(row.dataset.eid, 10);
    state.selectedEnthesisId = id;
    state.showEnthesisPins = true;
    const hit = state.enthesisAtlas.sites.find(x => x.id === id);
    if (hit) focusCameraOnEnthesis(hit);
    renderEnthesisTab();
  }));
}

