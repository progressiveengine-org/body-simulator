// SPDX-License-Identifier: AGPL-3.0-only
// Camera Rig, 2D Clinical Overlays, 60 FPS WebGL2 Render Loop & Progressive BSZ Stream Loader
"use strict";

function setCamMode(mode) {
  if (mode === "fly" && state.camMode !== "fly") {
    // Seamlessly initialize Free-Fly camera from current Orbit position!
    const effDist = state.dist;
    state.flyPos = [
      Math.cos(state.pitch)*Math.sin(state.yaw)*effDist + state.panX,
      Math.sin(state.pitch)*effDist + state.panY,
      Math.cos(state.pitch)*Math.cos(state.yaw)*effDist + state.panZ,
    ];
    state.flyYaw = state.yaw;
    state.flyPitch = -state.pitch;
  }
  state.camMode = mode;
  document.querySelectorAll("#cam-mode-toggle button").forEach(b => b.classList.toggle("active", b.dataset.cmode === mode));
  updateHudBanner(state.currentMeshKey === "FullSkeleton206" ? { name: "Complete 206-Bone Rigged CT Skeleton" } : findBone(state.selectedBoneId));
}

function resetCamera() {
  state.targetYaw = 0.24; state.targetPitch = 0.08; state.targetDist = 2.85;
  state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
  state.flyPos = [0.35, 0.20, 2.55]; state.flyYaw = 0.14; state.flyPitch = -0.05;
}

function toggleRuler() {
  state.rulerMode = !state.rulerMode;
  canvas.classList.toggle("ruler-cur", state.rulerMode);
  document.getElementById("btn-ruler").classList.toggle("active", state.rulerMode);
  if (!state.rulerMode) state.rulerPts = [];
  if (state.activeTab === "cam") renderCamTab();
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    overlay.width = canvas.clientWidth; overlay.height = canvas.clientHeight;
  }
}

function drawOverlay2D(mvp, m, scaleS) {
  const w = overlay.width, h = overlay.height;
  ctx2d.clearRect(0, 0, w, h);

  // Draw 2-Point 3D Millimeter Caliper (Ruler) line & distance badge
  if (state.rulerPts.length > 0 && mvp) {
    const sp = state.rulerPts.map(pt => projectPt(mvp, pt.world, w, h)).filter(Boolean);
    ctx2d.lineWidth = 2;
    ctx2d.strokeStyle = "#52e5ff";
    ctx2d.fillStyle = "#52e5ff";
    for (const p of sp) {
      ctx2d.beginPath(); ctx2d.arc(p[0], p[1], 5, 0, Math.PI * 2); ctx2d.fill();
    }
    if (sp.length === 2) {
      ctx2d.beginPath(); ctx2d.moveTo(sp[0][0], sp[0][1]); ctx2d.lineTo(sp[1][0], sp[1][1]); ctx2d.stroke();
      const a = state.rulerPts[0].local, b = state.rulerPts[1].local;
      const mm = Math.hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]) * 1000.0;
      const mx = 0.5*(sp[0][0]+sp[1][0]), my = 0.5*(sp[0][1]+sp[1][1]) - 10;
      const txt = `${mm.toFixed(1)} mm`;
      ctx2d.font = "bold 12px system-ui, sans-serif";
      const tw = ctx2d.measureText(txt).width + 14;
      ctx2d.fillStyle = "rgba(10, 16, 26, 0.90)";
      ctx2d.fillRect(mx - tw/2, my - 14, tw, 20);
      ctx2d.strokeStyle = "#52e5ff";
      ctx2d.strokeRect(mx - tw/2, my - 14, tw, 20);
      ctx2d.fillStyle = "#8ef0ff";
      ctx2d.textAlign = "center";
      ctx2d.fillText(txt, mx, my);
    }
  }

  // Draw Live 3D Load Force Vectors, CoM Floor Plumb Line & Joint Pressure Badges
  const rep = state.lastLoadReport;
  if (rep && state.showForceVectors && (state.activeTab === "loads" || state.loadPreset !== "none") && mvp && state.lastModel && m.key === "FullSkeleton206") {
    const mvpModel = mat4Mul(mvp, state.lastModel);
    const drawBadge = (p3, txt, borderCol, textCol) => {
      const sp = projectPt(mvpModel, p3, w, h);
      if (!sp) return;
      ctx2d.font = "bold 11px system-ui, sans-serif";
      const tw = ctx2d.measureText(txt).width + 12;
      ctx2d.fillStyle = "rgba(9, 14, 22, 0.90)";
      ctx2d.fillRect(sp[0] - tw/2, sp[1] - 11, tw, 18);
      ctx2d.strokeStyle = borderCol;
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeRect(sp[0] - tw/2, sp[1] - 11, tw, 18);
      ctx2d.fillStyle = textCol;
      ctx2d.textAlign = "center";
      ctx2d.fillText(txt, sp[0], sp[1] + 2);
    };
    // 1. Center of Mass (CoM) vertical plumb line onto Studio Floor (Y=0) + Balance Circle
    const pCom = projectPt(mvpModel, rep.comW, w, h);
    const pComFloor = projectPt(mvpModel, [rep.comW[0], 0.0, rep.comW[2]], w, h);
    const pBos = projectPt(mvpModel, [rep.bosMid[0], 0.0, rep.bosMid[2]], w, h);
    if (pCom && pComFloor) {
      const balCol = rep.comErrMm < 22 ? "#45d483" : (rep.comErrMm < 45 ? "#f5b942" : "#ff6b6b");
      ctx2d.strokeStyle = balCol; ctx2d.lineWidth = 1.8; ctx2d.setLineDash([4, 3]);
      ctx2d.beginPath(); ctx2d.moveTo(pCom[0], pCom[1]); ctx2d.lineTo(pComFloor[0], pComFloor[1]); ctx2d.stroke();
      ctx2d.setLineDash([]);
      ctx2d.fillStyle = balCol; ctx2d.beginPath(); ctx2d.arc(pComFloor[0], pComFloor[1], 5, 0, Math.PI*2); ctx2d.fill();
      if (pBos) {
        ctx2d.strokeStyle = "#52b7ff"; ctx2d.lineWidth = 1.5;
        ctx2d.beginPath(); ctx2d.arc(pBos[0], pBos[1], 9, 0, Math.PI*2); ctx2d.stroke();
      }
    }
    // 2. External Payload Gravity/Inertial Force Arrows + Mass Badges
    for (const pl of rep.payloadWorld) {
      const p0 = projectPt(mvpModel, pl.p, w, h);
      const fDir = v3Scale(pl.f, 0.0014);
      const p1 = projectPt(mvpModel, v3Add(pl.p, fDir), w, h);
      if (p0 && p1) {
        ctx2d.strokeStyle = "#ff6b6b"; ctx2d.fillStyle = "#ff6b6b"; ctx2d.lineWidth = 3;
        ctx2d.beginPath(); ctx2d.moveTo(p0[0], p0[1]); ctx2d.lineTo(p1[0], p1[1]); ctx2d.stroke();
        ctx2d.beginPath(); ctx2d.arc(p1[0], p1[1], 4.5, 0, Math.PI*2); ctx2d.fill();
        drawBadge(v3Add(pl.p, fDir), pl.lbl, "#ff6b6b", "#ffb8b8");
      }
    }
    // 3. L5/S1 Lumbar Disc Compression & Pressure Badge
    const lCol = rep.niosh > 1.0 ? "#ff6b6b" : (rep.niosh > 0.65 ? "#f5b942" : "#45d483");
    drawBadge(rep.pW[1], `L5/S1: ${rep.l5Kgf.toFixed(0)} kgf · ${rep.l5Mpa.toFixed(2)} MPa`, lCol, "#eef6ff");
  }

  // Draw Live 3D Clinical Pathology & Congenital Anomaly Callout Badges (multi-layer!)
  if ((state.activePathos.size > 0 || m.key === "FemurRightOsteosarcoma") && mvp && state.lastModel) {
    const mvpModel = mat4Mul(mvp, state.lastModel);
    const imp = getPathologyImpact();
    const callouts = [...state.activeCallouts];
    if (m.key === "FemurRightOsteosarcoma") {
      callouts.push({ anchor: [0.02, -0.10, 0.02], lbl: `Osteosarcoma · Sunburst + Codman · Mirels ${imp.mirels}/12`, danger: true });
    } else if (state.activePathos.has(5) && state.lastLoadReport) {
      callouts.push({ anchor: state.lastLoadReport.pW[2], lbl: `Scoliosis · Cobb ${Math.round(state.activePathos.get(5).cobb || state.pathoCobbDeg)}°`, danger: false });
    }
    for (const co of callouts) {
      const sp = projectPt(mvpModel, co.anchor, w, h);
      if (!sp) continue;
      ctx2d.font = "bold 11px system-ui, sans-serif";
      const tw = ctx2d.measureText(co.lbl).width + 14;
      const bx = sp[0] + 14, by = sp[1] - 18;
      ctx2d.strokeStyle = co.danger ? "#ff6b6b" : "#52b7ff"; ctx2d.lineWidth = 1.5;
      ctx2d.beginPath(); ctx2d.moveTo(sp[0], sp[1]); ctx2d.lineTo(bx, by + 9); ctx2d.stroke();
      ctx2d.fillStyle = co.danger ? "rgba(38, 10, 14, 0.92)" : "rgba(10, 22, 38, 0.92)";
      ctx2d.fillRect(bx, by, tw, 18);
      ctx2d.strokeRect(bx, by, tw, 18);
      ctx2d.fillStyle = co.danger ? "#ffc2c2" : "#bde4ff"; ctx2d.textAlign = "left";
      ctx2d.fillText(co.lbl, bx + 7, by + 13);
    }
  }

  // Draw Interactive 3D Morphable TA2 Enthesis Pins (734 muscle/ligament cortical footprints!)
  state.lastEnthesisScreenPts = [];
  if (state.showEnthesisPins && state.enthesisAtlas && mvp && state.lastModel && m) {
    const mvpModel = mat4Mul(mvp, state.lastModel);
    const ageM = Math.max(0, Math.min(1, (state.ageYears - 28.0) / 54.0));
    const sxm = state.sexMorph;
    const list = getFilteredEntheses(m);
    const cp = state.lastCamPos || [0, 0, 2.8];
    let selDraw = null;
    for (let i = 0; i < list.length; ++i) {
      const s = list[i];
      const mp = computeEnthesisMeshPos(s, m, sxm, ageM, state.lastRigData);
      const sp = projectPt(mvpModel, mp, w, h);
      if (!sp || sp[0] < -10 || sp[0] > w + 10 || sp[1] < -10 || sp[1] > h + 10) continue;
      const wp = transformPt(state.lastModel, mp);
      const vx = cp[0] - wp[0], vy = cp[1] - wp[1], vz = cp[2] - wp[2];
      const vl = Math.hypot(vx, vy, vz) || 1;
      const frontDot = (s.nf[0]*vx + s.nf[1]*vy + s.nf[2]*vz) / vl;
      const isSel = (s.id === state.selectedEnthesisId);
      const k = ENTHESIS_KINDS[s.kind] || ENTHESIS_KINDS[0];
      state.lastEnthesisScreenPts.push({ id: s.id, x: sp[0], y: sp[1], front: frontDot > -0.10 });
      if (isSel) {
        selDraw = { s, sp, col: k.col };
        continue;
      }
      ctx2d.save();
      ctx2d.globalAlpha = frontDot > -0.05 ? 0.88 : 0.18;
      ctx2d.fillStyle = k.col;
      ctx2d.beginPath();
      ctx2d.arc(sp[0], sp[1], frontDot > -0.05 ? 3.4 : 2.1, 0, Math.PI * 2);
      ctx2d.fill();
      if (frontDot > 0.05) {
        ctx2d.strokeStyle = "rgba(8,12,20,0.85)";
        ctx2d.lineWidth = 1.0;
        ctx2d.stroke();
      }
      ctx2d.restore();
    }
    if (selDraw) {
      const { s, sp, col } = selDraw;
      ctx2d.save();
      ctx2d.strokeStyle = "#ffffff";
      ctx2d.lineWidth = 2.0;
      ctx2d.beginPath(); ctx2d.arc(sp[0], sp[1], 7.5, 0, Math.PI * 2); ctx2d.stroke();
      ctx2d.fillStyle = col;
      ctx2d.beginPath(); ctx2d.arc(sp[0], sp[1], 4.5, 0, Math.PI * 2); ctx2d.fill();
      const lbl = `${s.name} · ${s.load} N`;
      ctx2d.font = "bold 11px system-ui, sans-serif";
      const tw = ctx2d.measureText(lbl).width + 14;
      const bx = Math.min(w - tw - 8, sp[0] + 13);
      const by = Math.max(8, sp[1] - 20);
      ctx2d.fillStyle = "rgba(8, 14, 24, 0.94)";
      ctx2d.fillRect(bx, by, tw, 20);
      ctx2d.strokeStyle = col;
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeRect(bx, by, tw, 20);
      ctx2d.fillStyle = "#ffffff";
      ctx2d.textAlign = "left";
      ctx2d.fillText(lbl, bx + 7, by + 14);
      ctx2d.restore();
    }
  }

  // Calibrated Millimeter Scale Bar in Orthographic Clinical Mode
  const sb = document.getElementById("scale-bar");
  if (state.projMode === "ortho" && m) {
    sb.classList.add("show");
    const halfHWorld = state.dist * 0.38;
    const pxPerMeterWorld = (h * 0.5) / halfHWorld;
    const pxPerMeterBone = pxPerMeterWorld * scaleS;
    const targetMm = (m.key === "FullSkeleton206") ? 200 : 50;
    const barPx = Math.max(24, Math.min(180, (targetMm * 0.001) * pxPerMeterBone));
    document.getElementById("scale-bar-lbl").textContent = `${targetMm} mm (Ortho)`;
    document.getElementById("scale-bar-line").style.width = `${barPx.toFixed(0)}px`;
  } else {
    sb.classList.remove("show");
  }
}

function frame(nowMs) {
  resize();
  const dt = Math.min(0.05, Math.max(0.001, (nowMs - state.lastFrameMs) * 0.001));
  state.lastFrameMs = nowMs;
  state.fpsSmoothed = state.fpsSmoothed * 0.92 + (1.0 / dt) * 0.08;
  if (state.playing) state.simTime += dt * state.animSpeed;

  // Smoothly damp Orbit camera
  const damp = 1.0 - Math.exp(-dt * 14.0);
  state.yaw += (state.targetYaw - state.yaw) * damp;
  state.pitch += (state.targetPitch - state.pitch) * damp;
  state.dist += (state.targetDist - state.dist) * damp;
  state.panX += (state.targetPanX - state.panX) * damp;
  state.panY += (state.targetPanY - state.panY) * damp;
  state.panZ += (state.targetPanZ - state.panZ) * damp;

  // Free-Fly 6-DoF WASD + Q/E navigation
  if (state.keysDown.size > 0) {
    if (state.camMode !== "fly") setCamMode("fly");
    const mult = (state.keysDown.has("ShiftLeft") || state.keysDown.has("ShiftRight")) ? 2.8
               : ((state.keysDown.has("AltLeft") || state.keysDown.has("AltRight")) ? 0.18 : 1.0);
    const spd = state.flySpeed * mult * dt;
    const fwd = [-Math.sin(state.flyYaw)*Math.cos(state.flyPitch), Math.sin(state.flyPitch), -Math.cos(state.flyYaw)*Math.cos(state.flyPitch)];
    const rgt = [Math.cos(state.flyYaw), 0, -Math.sin(state.flyYaw)];
    if (state.keysDown.has("KeyW")) for (let k=0;k<3;++k) state.flyPos[k] += fwd[k]*spd;
    if (state.keysDown.has("KeyS")) for (let k=0;k<3;++k) state.flyPos[k] -= fwd[k]*spd;
    if (state.keysDown.has("KeyD")) for (let k=0;k<3;++k) state.flyPos[k] += rgt[k]*spd;
    if (state.keysDown.has("KeyA")) for (let k=0;k<3;++k) state.flyPos[k] -= rgt[k]*spd;
    if (state.keysDown.has("KeyE")) state.flyPos[1] += spd;
    if (state.keysDown.has("KeyQ")) state.flyPos[1] -= spd;
  }

  const m = state.activeMesh;
  if (m) {
    const ageMorph = (state.ageYears - 28.0) / (82.0 - 28.0);
    const isQuartet = (state.sexMode === "quartet" && m.key === "FullSkeleton206");
    const isCompare = (state.sexMode === "compare") || (state.sexMode === "quartet" && !isQuartet);
    const isMulti = isQuartet || isCompare;
    const cmpSig = isQuartet ? "quartet" : (isCompare ? "compare" : "single");
    if (state._lastCmpSig !== cmpSig) {
      state._lastCmpSig = cmpSig;
      const cl = document.getElementById("compare-labels");
      if (cl) {
        cl.classList.toggle("show", isMulti);
        cl.classList.toggle("quartet", isQuartet);
        if (isQuartet) {
          cl.innerHTML =
            '<span class="compare-tag fem">Female (Full Body)</span>' +
            '<span class="compare-tag mal">Male (Full Body)</span>' +
            '<span class="compare-tag fem org">Female (Skeleton + Organs)</span>' +
            '<span class="compare-tag mal org">Male (Skeleton + Organs)</span>';
        } else if (isCompare) {
          cl.innerHTML =
            '<span class="compare-tag fem">Female CT Mean</span>' +
            '<span class="compare-tag mal">Male CT Mean</span>';
        }
      }
    }
    const rigF = computeJointMatrices(m, isMulti ? 0.0 : state.sexMorph, ageMorph, state.simTime);
    const rigM = isMulti ? computeJointMatrices(m, 1.0, ageMorph, state.simTime) : null;
    const hScale = (m.key === "FullSkeleton206")
      ? (state.heightM / (1.624 * (1 - state.sexMorph) + 1.753 * state.sexMorph))
      : 1.0;
    const scaleS = m.normScale * (isQuartet ? 0.78 : (isCompare ? 0.68 : 1.0)) * hScale;
    if (m.key === "FullSkeleton206" && !isMulti) {
      const rep = computeLoadMetrics(m, rigF, state.simTime);
      state.lastLoadReport = rep;
      if (rep) state.jointStressArr.set(rep.stressArr);
      if (state.activeTab === "loads" && Math.floor(nowMs / 180) !== state._lastLoadUiTick) {
        state._lastLoadUiTick = Math.floor(nowMs / 180);
        const kv = document.getElementById("loads-kv");
        if (kv && rep) {
          const nc = rep.niosh > 1.0 ? "var(--red)" : (rep.niosh > 0.65 ? "var(--amber)" : "var(--green)");
          kv.innerHTML = `
            <div class="kv"><span>L5/S1 Comp.</span><strong style="color:${nc}">${rep.l5Kgf.toFixed(0)} kgf</strong></div>
            <div class="kv"><span>Disc Pressure</span><strong style="color:${nc}">${rep.l5Mpa.toFixed(2)} MPa</strong></div>
            <div class="kv"><span>L5/S1 Shear</span><strong>${rep.l5ShearKgf.toFixed(1)} kgf</strong></div>
            <div class="kv"><span>Fracture Limit</span><strong>${rep.vertLimKgf.toFixed(0)} kgf</strong></div>
            <div class="kv"><span>Foot Split L/R</span><strong>${Math.round(rep.leftPct)}% / ${Math.round(rep.rightPct)}%</strong></div>
            <div class="kv"><span>CoM Offset</span><strong>${rep.comErrMm.toFixed(0)} mm</strong></div>
            <div class="kv"><span>R-Shoulder</span><strong>${rep.joints[9].kgf.toFixed(1)} kgf</strong></div>
            <div class="kv"><span>Disc Life (1k/d)</span><strong>${rep.wearYrs >= 79 ? ">80 yrs" : rep.wearYrs.toFixed(1)+" yrs"}</strong></div>
          `;
        }
      }
    }

    // Joint Lock-Follow target tracking!
    if (state.camMode === "track" && m.rigged && rigF.worldPivots[state.trackJointId]) {
      const jp = rigF.worldPivots[state.trackJointId];
      state.targetPanX = (jp[0] - m.center[0]) * scaleS;
      state.targetPanY = (jp[1] - m.center[1]) * scaleS;
      state.targetPanZ = (jp[2] - m.center[2]) * scaleS;
    }

    const aspect = canvas.width / Math.max(1, canvas.height);
    let camPos, lookCtr;
    if (state.camMode === "fly") {
      camPos = [...state.flyPos];
      const fx = -Math.sin(state.flyYaw)*Math.cos(state.flyPitch);
      const fy = Math.sin(state.flyPitch);
      const fz = -Math.cos(state.flyYaw)*Math.cos(state.flyPitch);
      lookCtr = [camPos[0]+fx, camPos[1]+fy, camPos[2]+fz];
    } else {
      const compareBoost = isQuartet ? 1.38 : (isCompare ? 1.50 : 1.0);
      const effDist = (state.dist * compareBoost) / Math.min(1.0, aspect * 0.94);
      camPos = [
        Math.cos(state.pitch)*Math.sin(state.yaw)*effDist + state.panX,
        Math.sin(state.pitch)*effDist + state.panY,
        Math.cos(state.pitch)*Math.cos(state.yaw)*effDist + state.panZ,
      ];
      lookCtr = [state.panX, state.panY, state.panZ];
    }
    const view = mat4LookAt(camPos, lookCtr, [0, 1, 0]);
    state.lastCamPos = camPos;
    const proj = (state.projMode === "ortho")
      ? mat4Ortho(state.dist * 0.38, aspect, 0.01, 40.0)
      : mat4Persp(state.fovDeg * DEG2RAD, aspect, 0.02, 50.0);
    const mvp = mat4Mul(proj, view);
    state.lastMvp = mvp;

    const bminA = Math.min(m.bminF[state.sliceAxis], m.bminM[state.sliceAxis]);
    const bmaxA = Math.max(m.bmaxF[state.sliceAxis], m.bmaxM[state.sliceAxis]);
    const sliceVal = (state.sliceNorm >= 1.02) ? 1e6 : (bminA + (state.sliceNorm * 0.5 + 0.5) * (bmaxA - bminA));
    const isSpecialSpecimen = (m.key === "FemurRightOsteosarcoma" || m.key === "MolarCariesSpecimen" || m.key.startsWith("Histology"));
    const effPathoKind = isSpecialSpecimen ? 0 : state.pathoKind;
    const effPathoSev = effPathoKind === 0 ? 0.0 : state.pathoSeverity;
    getPathologyImpact(); // refreshes state.pathoMaskArr for multi-layer shader uniforms
    const effPathoMask = isSpecialSpecimen
      ? new Float32Array(32) : state.pathoMaskArr;
    let hideTooth = [0, 0, 0, 0];
    if ((state.activePathos.has(30) || state.activePathos.has(27)) &&
        (m.key === "FullSkeleton206" || m.key === "CraniumMandible" || m.key === "Mandible")) {
      const hCfg = state.activePathos.get(30) || state.activePathos.get(27);
      const hTc = resolveWebFdiTooth(m, hCfg.fdi || state.pathoFdiTooth);
      if (hTc) {
        const sxm = state.sexMorph;
        hideTooth = [
          hTc.cF[0]*(1-sxm) + hTc.cM[0]*sxm + (hTc.cA[0]-hTc.cF[0])*ageMorph,
          hTc.cF[1]*(1-sxm) + hTc.cM[1]*sxm + (hTc.cA[1]-hTc.cF[1])*ageMorph,
          hTc.cF[2]*(1-sxm) + hTc.cM[2]*sxm + (hTc.cA[2]-hTc.cF[2])*ageMorph,
          hTc.pos >= 6 ? 0.0052 : 0.0040,
        ];
      }
    }

    // Studio Key Softbox Direction (rotatable via state.lightYawDeg)
    const lyR = state.lightYawDeg * DEG2RAD;
    const baseKx = (state.lightPreset === 4) ? 0.62 : (state.lightPreset === 5 ? 0.72 : 0.52);
    const baseKy = (state.lightPreset === 2) ? 0.88 : (state.lightPreset === 5 ? 0.40 : (state.lightPreset === 4 ? 0.62 : (state.lightPreset === 6 ? 0.78 : 0.72)));
    const baseKz = (state.lightPreset === 5) ? 0.56 : 0.54;
    const rkx = baseKx * Math.cos(lyR) + baseKz * Math.sin(lyR);
    const rkz = -baseKx * Math.sin(lyR) + baseKz * Math.cos(lyR);
    const kl = Math.hypot(rkx, baseKy, rkz) || 1;
    const keyDir = [rkx / kl, baseKy / kl, rkz / kl];

    const isXray = (state.renderMode === 1);
    const wantFancy = !isXray && (state.gfxQuality !== "fast");
    const wantXrayPipe = isXray && (state.gfxQuality !== "fast");
    const shSize = (state.gfxQuality === "ultra") ? 2048 : 1024;
    if (wantFancy || wantXrayPipe) rebuildRenderTargets(canvas.width, canvas.height, shSize);
    const usePipeline = wantFancy && rts.ready;
    const useXrayPipe = wantXrayPipe && rts.ready;

    // Stage 4.32 (v133) Camera-Fitted Dynamic Shadow Frustum:
    // Tightens shadow map resolution up to 4.8x when zooming in on faces, eyes, hands, or viscera!
    const baseShHalf = isQuartet ? 2.45 : (isCompare ? 1.62 : 1.16);
    let shadowHalf = baseShHalf;
    let shCtr = [0, 0, 0];
    if (!isQuartet && !isCompare && state.camMode === "orbit") {
      const visH = state.dist * Math.tan(state.fovDeg * 0.5 * DEG2RAD) * Math.max(1.0, aspect);
      shadowHalf = Math.min(1.16, Math.max(0.24, visH * 1.55 + 0.10));
      const fBlend = Math.min(1.0, Math.max(0.0, (1.12 - shadowHalf) / 0.30));
      shCtr = [lookCtr[0] * fBlend, lookCtr[1] * fBlend, lookCtr[2] * fBlend];
    }
    const lightEye = [shCtr[0] + keyDir[0] * 3.4, shCtr[1] + keyDir[1] * 3.4, shCtr[2] + keyDir[2] * 3.4];
    const lightVP = mat4Mul(mat4Ortho(shadowHalf, 1.0, 0.5, 6.8), mat4LookAt(lightEye, shCtr, [0, 1, 0]));

    // Update live DriveSim 3D Cockpit Hardware VAO & telemetry readout when a DriveSim preset is active!
    if (rigF && rigF.driveMeta) {
      state.lastDriveMeta = rigF.driveMeta;
      updateDriveSimCockpitGpu(rigF.driveMeta);
      if (state.activeTab === "pose" && Math.floor(nowMs / 140) !== state._lastDsUiTick) {
        state._lastDsUiTick = Math.floor(nowMs / 140);
        const dkv = document.getElementById("ds-live-kv");
        const dl = state.driveLiveInfo;
        if (dkv && dl) {
          dkv.innerHTML = `
            <div class="kv"><span>Steer</span><strong>${Math.round(dl.steerDeg)}&deg;${dl.xover ? " (X-Over)" : ""}</strong></div>
            <div class="kv"><span>Palm Err L/R</span><strong>${dl.palmErrL.toFixed(1)} / ${dl.palmErrR.toFixed(1)} mm</strong></div>
            <div class="kv"><span>Grip L / R</span><strong>${dl.gripL} / ${dl.gripR}</strong></div>
            <div class="kv"><span>Pedals C/B/T</span><strong>${Math.round(dl.clutch01*100)}/${Math.round(dl.brake01*100)}/${Math.round(dl.throttle01*100)}%</strong></div>
          `;
        }
      }
    } else {
      state.lastDriveMeta = null;
      cockpitGpu.numIndices = 0;
    }

    // Shared draw helper honoring hidden parts, live watertight fractures, surgical osteotomies/hardware,
    // Patellar tracking, 38-bone articulated DriveSim finger wrapping, cockpit props & pathology overlays!
    const fCache = getActiveFractureCache(m);
    const sCache = getActiveSurgeryCache(m);
    const emitMeshTriangles = (tumorOvs, rigData, jointMatLoc, useRigLoc, hideMusclesOverride, sexMorphVal = state.sexMorph) => {
      gl.bindVertexArray(m.vao);
      const needPatSplit = Boolean(m.rigged && rigData && rigData.patActive && jointMatLoc && m.parts && m.parts.length > 1);
      const needFingerSplit = Boolean(m.rigged && rigData && rigData.fingerMats && rigData.fingerMats.size > 0 && jointMatLoc && m.parts && m.parts.length > 1);
      const hasFracSkip = Boolean(fCache && fCache.replacedParts && fCache.replacedParts.size > 0);
      const hasSurgSkip = Boolean(sCache && sCache.replacedParts && sCache.replacedParts.size > 0);
      const hasLigHide = !state.showLigaments;
      const hasMusHide = !state.showMuscles || Boolean(hideMusclesOverride);
      const hasFasHide = !state.showFascia || Boolean(hideMusclesOverride);
      const hasAdiHide = !state.showAdipose || Boolean(hideMusclesOverride);
      const hasSkinHide = !state.showSkin || Boolean(hideMusclesOverride);
      const hasNrvHide = !state.showNerves;
      const hasOrgHide = !state.showOrgans;
      const hasLungHide = !state.showLungs;
      const hasHepHide = !state.showHepatobiliary;
      const hasGiHide = !state.showGI;
      const hasRenalHide = !state.showRenal;
      const hasCnsHide = !state.showCns;
      const hasEndoHide = !state.showEndocrine;
      const hasLymphHide = !state.showLymph;
      const hasVascHide = !state.showVessels;
      const hasReproSexSplit = Boolean(m.parts && m.parts.some(p => p.name === "Organ_ReproductiveFemale" || p.name === "Organ_ReproductiveMale"));
      if (!needPatSplit && !needFingerSplit && !hasFracSkip && !hasSurgSkip && !hasLigHide && !hasMusHide && !hasFasHide && !hasAdiHide && !hasSkinHide && !hasNrvHide && !hasOrgHide && !hasLungHide && !hasHepHide && !hasGiHide && !hasRenalHide && !hasCnsHide && !hasEndoHide && !hasLymphHide && !hasVascHide && !hasReproSexSplit && (state.hiddenParts.size === 0 || !m.parts || m.parts.length <= 1)) {
        gl.drawElements(gl.TRIANGLES, m.numIndices, gl.UNSIGNED_INT, 0);
      } else {
        let runStart = -1, runCount = 0;
        let curDepthBias = false;
        const setDepthBias = (wantBias) => {
          if (wantBias === curDepthBias) return;
          if (wantBias) {
            gl.enable(gl.POLYGON_OFFSET_FILL);
            gl.polygonOffset(1.8, 2.5);
          } else {
            gl.disable(gl.POLYGON_OFFSET_FILL);
          }
          curDepthBias = wantBias;
        };
        const flushRun = () => {
          if (runCount > 0) {
            gl.drawElements(gl.TRIANGLES, runCount, gl.UNSIGNED_INT, runStart * 4);
            runStart = -1; runCount = 0;
          }
        };
        const workPacked = (needPatSplit || needFingerSplit) ? new Float32Array(rigData.packed) : null;
        for (let pi = 0; pi < m.parts.length; ++pi) {
          const pt = m.parts[pi];
          const isOuterSkinPart = (pt.name.startsWith("Skin_") || pt.name.startsWith("Eyes_") || pt.name.startsWith("Hair_"));
          const wantSubdermalBias = (state.showSkin && !hideMusclesOverride && state.renderMode !== 1 && !isOuterSkinPart);
          const isRespPart = (pt.name.startsWith("Organ_Lung") || pt.name === "Organ_TracheaLarynx" || pt.name === "Organ_BronchialTree" || pt.name === "Organ_Diaphragm" || pt.name === "Organ_ParietalPleura" || pt.name.startsWith("Nasal_") || pt.name.startsWith("Pharynx_") || pt.name.startsWith("Larynx_"));
          const isHepPart = (pt.name === "Organ_Liver" || pt.name === "Organ_GallbladderBiliary" || pt.name === "Organ_PortalHepaticVessels" || pt.name === "Organ_Pancreas" || pt.name === "Organ_Spleen");
          const isGiPart = (pt.name === "Organ_UpperGI" || pt.name === "Organ_SmallIntestine" || pt.name === "Organ_LargeIntestine" || pt.name === "Organ_GiMesentery" || pt.name === "Organ_GiVessels");
          const isRenalPart = (pt.name === "Organ_Kidneys" || pt.name === "Organ_AdrenalGlands" || pt.name === "Organ_UretersBladder" || pt.name === "Organ_RenalVessels");
          const isCnsPart = (pt.name === "Organ_Cerebrum" || pt.name === "Organ_DeepBrainVentricles" || pt.name === "Organ_CerebellumBrainstem" || pt.name === "Organ_CerebralVessels" || pt.name === "Organ_MeningesDura" || pt.name === "Organ_SpinalCord" || pt.name.startsWith("Lacrimal_") || pt.name.startsWith("Auricle_"));
          const isEndoPart = (pt.name === "Organ_EndocrineGlands" || pt.name === "Organ_ReproductiveFemale" || pt.name === "Organ_ReproductiveMale");
          const isLymphPart = (pt.name.startsWith("Lymph_") || pt.name === "Organ_LymphaticSystem" || pt.name === "Organ_LymphVenousConfluence");
          const isVascPart = pt.name.startsWith("Vascular_");
          const isWrongSexRepro = (pt.name === "Organ_ReproductiveMale" && sexMorphVal < 0.5) || (pt.name === "Organ_ReproductiveFemale" && sexMorphVal >= 0.5);
          const isCardPart = pt.name.startsWith("Organ_") && !isRespPart && !isHepPart && !isGiPart && !isRenalPart && !isCnsPart && !isEndoPart && !isLymphPart;
          if (state.hiddenParts.has(pt.name) ||
              (hasLigHide && pt.name.startsWith("Ligaments_")) ||
              (hasMusHide && pt.name.startsWith("Muscles_")) ||
              (hasFasHide && pt.name.startsWith("Fascia_")) ||
              (hasAdiHide && pt.name.startsWith("Adipose_")) ||
              (state.showSkin && (pt.name === "Adipose_FacialPads" || pt.name === "Muscles_HeadNeck" || pt.name.startsWith("Nasal_") || pt.name.startsWith("Lacrimal_") || pt.name.startsWith("Auricle_") || pt.name.startsWith("Pharynx_") || pt.name.startsWith("Larynx_") || pt.name.startsWith("Hand") || pt.name.startsWith("Foot") || pt.name.startsWith("Tal_") || pt.name.startsWith("Cal_") || pt.name.startsWith("Nav_") || pt.name.startsWith("Cub_") || pt.name.includes("Cun_") || pt.name === "Muscles_ForearmHand" || pt.name === "Muscles_LowerLegFoot")) ||
              (hasSkinHide && (pt.name.startsWith("Skin_") || pt.name.startsWith("Eyes_") || pt.name.startsWith("Hair_"))) ||
              (hasNrvHide && pt.name.startsWith("Nerves_")) ||
              (hasOrgHide && isCardPart) ||
              (hasLungHide && isRespPart) ||
              (hasHepHide && isHepPart) ||
              (hasGiHide && isGiPart) ||
              (hasRenalHide && isRenalPart) ||
              (hasCnsHide && isCnsPart) ||
              (hasEndoHide && isEndoPart) ||
              (hasLymphHide && isLymphPart) ||
              (hasVascHide && isVascPart) ||
              isWrongSexRepro ||
              (hasFracSkip && fCache.replacedParts.has(pt.name)) ||
              (hasSurgSkip && sCache.replacedParts.has(pt.name))) {
            flushRun();
            continue;
          }
          if (needPatSplit && (pt.name === "Patella_L" || pt.name === "Patella_R")) {
            flushRun();
            setDepthBias(wantSubdermalBias);
            const isL = (pt.name === "Patella_L");
            workPacked.set(isL ? rigData.patMats[0] : rigData.patMats[1], (isL ? 14 : 15) * 16);
            gl.uniformMatrix4fv(jointMatLoc, false, workPacked);
            gl.drawElements(gl.TRIANGLES, pt.iCount, gl.UNSIGNED_INT, pt.iStart * 4);
            workPacked.set(isL ? rigData.mats[14] : rigData.mats[15], (isL ? 14 : 15) * 16);
            gl.uniformMatrix4fv(jointMatLoc, false, rigData.packed);
            continue;
          }
          if (needFingerSplit && rigData.fingerMats.has(pt.name)) {
            flushRun();
            setDepthBias(wantSubdermalBias);
            const jIdx = pt.name.startsWith("Radius_")
              ? (pt.name.endsWith("_L") ? 10 : 11)
              : (pt.name.endsWith("_L") ? 12 : 13);
            workPacked.set(rigData.fingerMats.get(pt.name), jIdx * 16);
            gl.uniformMatrix4fv(jointMatLoc, false, workPacked);
            gl.drawElements(gl.TRIANGLES, pt.iCount, gl.UNSIGNED_INT, pt.iStart * 4);
            workPacked.set(rigData.mats[jIdx], jIdx * 16);
            gl.uniformMatrix4fv(jointMatLoc, false, rigData.packed);
            continue;
          }
          if (wantSubdermalBias !== curDepthBias) {
            flushRun();
            setDepthBias(wantSubdermalBias);
          }
          if (runStart < 0) { runStart = pt.iStart; runCount = pt.iCount; }
          else if (pt.iStart === runStart + runCount) { runCount += pt.iCount; }
          else {
            flushRun();
            runStart = pt.iStart; runCount = pt.iCount;
          }
        }
        flushRun();
        setDepthBias(false);
      }
      if (fCache && fCache.vao && fCache.numIndices > 0) {
        gl.bindVertexArray(fCache.vao);
        gl.drawElements(gl.TRIANGLES, fCache.numIndices, gl.UNSIGNED_INT, 0);
      }
      if (sCache && sCache.vao && sCache.numIndices > 0) {
        gl.bindVertexArray(sCache.vao);
        gl.drawElements(gl.TRIANGLES, sCache.numIndices, gl.UNSIGNED_INT, 0);
      }
      if (tumorOvs && tumorOvs.length > 0) {
        for (const ov of tumorOvs) {
          gl.bindVertexArray(ov.vao);
          gl.drawElements(gl.TRIANGLES, ov.numIndices, gl.UNSIGNED_INT, 0);
        }
      }
      // Live DriveSim 3D Cockpit Hardware (steering wheel/yoke/bars, levers, shifter & 2/3-pedal bank!)
      if (rigData && rigData.driveMeta && state.driveShowProps && cockpitGpu.vao && cockpitGpu.numIndices > 0) {
        if (isMulti) updateDriveSimCockpitGpu(rigData.driveMeta);
        if (useRigLoc) gl.uniform1i(useRigLoc, 0);
        gl.bindVertexArray(cockpitGpu.vao);
        gl.drawElements(gl.TRIANGLES, cockpitGpu.numIndices, gl.UNSIGNED_INT, 0);
        if (useRigLoc) gl.uniform1i(useRigLoc, m.rigged ? 1 : 0);
      }
      gl.bindVertexArray(null);
    };

    const prepInstance = (offsetX, sxMorph, rigData, hideMuscles = false) => {
      const model = mat4ScaleTrans(scaleS, -m.center[0]*scaleS + offsetX, -m.center[1]*scaleS, -m.center[2]*scaleS);
      const tumorOvs = (m.key === "FullSkeleton206" || m.key === "CraniumMandible" || m.key === "Mandible")
        ? getPathologyOverlays(m) : [];
      let lesionRest = state.activeLesionRest;
      const callouts = [];
      for (const ov of tumorOvs) {
        const lx = ov.cF[0]*(1-sxMorph) + ov.cM[0]*sxMorph + (ov.cA[0]-ov.cF[0])*ageMorph;
        const ly = ov.cF[1]*(1-sxMorph) + ov.cM[1]*sxMorph + (ov.cA[1]-ov.cF[1])*ageMorph;
        const lz = ov.cF[2]*(1-sxMorph) + ov.cM[2]*sxMorph + (ov.cA[2]-ov.cF[2])*ageMorph;
        const wp = transformPt(rigData.mats[ov.jidVal], [lx, ly, lz]);
        if (ov.kind === 1 || ov.kind === 2) {
          lesionRest = [lx, ly, lz];
          state.activeLesionRest = lesionRest;
          state.activeLesionWorld = wp;
        }
        const pm = PATHO_CATALOG[ov.kind];
        if (pm) callouts.push({ anchor: wp, lbl: pm.short, danger: pm.danger });
      }
      state.activeCallouts = callouts;
      state.lastRigData = rigData;
      return { model, sxMorph, rigData, tumorOvs, lesionRest, hideMuscles };
    };

    const instances = isQuartet
      ? [
          prepInstance(-1.14, 0.0, rigF, false),
          prepInstance(-0.38, 1.0, rigM, false),
          prepInstance( 0.38, 0.0, rigF, true),
          prepInstance( 1.14, 1.0, rigM, true),
        ]
      : (isCompare
          ? [prepInstance(-0.68, 0.0, rigF, false), prepInstance(0.68, 1.0, rigM, false)]
          : [prepInstance(0.0, state.sexMorph, rigF, false)]);

    // ---- PASS 1: High-Res Soft Shadow Map + Subsurface Thickness Depth ----
    if (usePipeline) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, rts.shFbo);
      gl.viewport(0, 0, rts.shSize, rts.shSize);
      gl.colorMask(false, false, false, false);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
      gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.6, 2.2);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      gl.useProgram(shadowProg);
      gl.uniformMatrix4fv(sLoc.uLightVP, false, lightVP);
      gl.uniform1i(sLoc.uUseRig, m.rigged ? 1 : 0);
      gl.uniform1i(sLoc.uUseSpineSpline, (m.key === "FullSkeleton206") ? 1 : 0);
      gl.uniform1f(sLoc.uAgeMorph, ageMorph);
      gl.uniform1i(sLoc.uPathoKind, effPathoKind);
      gl.uniform1f(sLoc.uPathoSev, effPathoSev);
      gl.uniform1fv(sLoc.uPathoMask, effPathoMask);
      gl.uniform4f(sLoc.uHideToothPt, hideTooth[0], hideTooth[1], hideTooth[2], hideTooth[3]);
      gl.uniform1i(sLoc.uSliceAxis, state.sliceAxis);
      gl.uniform1f(sLoc.uSliceVal, sliceVal);
      gl.uniform1f(sLoc.uSliceFlip, state.sliceFlip);
      for (const inst of instances) {
        gl.uniformMatrix4fv(sLoc.uModel, false, inst.model);
        gl.uniformMatrix4fv(sLoc.uJointMats, false, inst.rigData.packed);
        gl.uniformMatrix4fv(sLoc.uSpineMats, false, inst.rigData.spinePacked);
        gl.uniform4fv(sLoc.uSpineBounds, inst.rigData.spineBounds);
        gl.uniform1f(sLoc.uSpineZ, inst.rigData.spineZ);
        gl.uniform1f(sLoc.uSexMorph, inst.sxMorph);
        gl.uniform3f(sLoc.uLesionCenter, inst.lesionRest[0], inst.lesionRest[1], inst.lesionRest[2]);
        emitMeshTriangles(inst.tumorOvs, inst.rigData, sLoc.uJointMats, sLoc.uUseRig, inst.hideMuscles, inst.sxMorph);
      }
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.colorMask(true, true, true, true);
    }

    // ---- PASS 2: Studio Cyclorama Backdrop + Shadow-Receiving Floor + PBR Bone MRT (or 2-Pass DICOM X-Ray Accum) ----
    if (usePipeline || useXrayPipe) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, rts.scFbo);
      gl.drawBuffers(useXrayPipe ? [gl.COLOR_ATTACHMENT0] : [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);

    if (isXray) {
      if (useXrayPipe) {
        gl.clearColor(0.0, 0.0, 0.0, 0.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      } else {
        gl.clearColor(0.012, 0.016, 0.022, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      }
    } else {
      gl.clearColor(0.0, 0.0, 0.0, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      // Photographic Studio Cyclorama Backdrop
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
      gl.useProgram(bgProg);
      gl.uniform1i(bgLoc.uLightPreset, state.lightPreset);
      gl.uniform1f(bgLoc.uExposure, state.exposure);
      gl.uniform1f(bgLoc.uHdrEncode, HDR_ENCODE);
      gl.uniform1i(bgLoc.uDirectOut, usePipeline ? 0 : 1);
      gl.bindVertexArray(quadVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true);

      // Physical Shadow-Receiving Studio Cyclorama Floor (pinned flush to Y == 0 under feet!)
      if (state.showStudioFloor && state.poseName !== "microgravity") {
        const floorLocalY = (m.key === "FullSkeleton206") ? 0.0 : Math.min(m.bminF[1], m.bminM[1]);
        const floorY = (floorLocalY - m.center[1]) * scaleS - 0.002;
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(floorProg);
        gl.uniformMatrix4fv(flLoc.uMvp, false, mvp);
        gl.uniform1f(flLoc.uFloorY, floorY);
        gl.uniformMatrix4fv(flLoc.uView, false, view);
        gl.uniformMatrix4fv(flLoc.uLightVP, false, lightVP);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, usePipeline ? rts.shDepth : null);
        gl.uniform1i(flLoc.uShadowMap, 0);
        gl.uniform1i(flLoc.uUseShadow, usePipeline ? 1 : 0);
        gl.uniform1f(flLoc.uShadowTexel, 1.0 / Math.max(1, rts.shSize));
        gl.uniform3f(flLoc.uCamPos, camPos[0], camPos[1], camPos[2]);
        gl.uniform3f(flLoc.uKeyDir, keyDir[0], keyDir[1], keyDir[2]);
        gl.uniform1i(flLoc.uLightPreset, state.lightPreset);
        gl.uniform1i(flLoc.uShowGrid, state.showFloorGrid ? 1 : 0);
        gl.uniform1f(flLoc.uExposure, state.exposure);
        gl.uniform1f(flLoc.uHdrEncode, HDR_ENCODE);
        gl.uniform1i(flLoc.uDirectOut, usePipeline ? 0 : 1);
        gl.bindVertexArray(floorVao);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.bindVertexArray(null);
        gl.disable(gl.BLEND);
      }
    }

    if (state.renderMode === 0 && state.sliceNorm >= 1.02) {
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    } else {
      gl.disable(gl.CULL_FACE);
    }

    const actProg = isXray ? xrayProg : prog;
    const actLoc = isXray ? xLoc : loc;
    gl.useProgram(actProg);
    gl.uniformMatrix4fv(actLoc.uMvp, false, mvp);
    if (actLoc.uView) gl.uniformMatrix4fv(actLoc.uView, false, view);
    if (actLoc.uLightVP) gl.uniformMatrix4fv(actLoc.uLightVP, false, lightVP);
    if (actLoc.uShadowMap) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, usePipeline ? rts.shDepth : null);
      gl.uniform1i(actLoc.uShadowMap, 0);
    }
    if (actLoc.uUseShadow) gl.uniform1i(actLoc.uUseShadow, usePipeline ? 1 : 0);
    if (actLoc.uShadowTexel) gl.uniform1f(actLoc.uShadowTexel, 1.0 / Math.max(1, rts.shSize));
    if (actLoc.uShadowHalf) gl.uniform1f(actLoc.uShadowHalf, shadowHalf);
    if (actLoc.uKeyDir) gl.uniform3f(actLoc.uKeyDir, keyDir[0], keyDir[1], keyDir[2]);
    if (actLoc.uLightPreset) gl.uniform1i(actLoc.uLightPreset, state.lightPreset);
    if (actLoc.uExposure) gl.uniform1f(actLoc.uExposure, state.exposure);
    gl.uniform1f(actLoc.uHdrEncode, HDR_ENCODE);
    gl.uniform1i(actLoc.uDirectOut, (usePipeline || useXrayPipe) ? 0 : 1);
    gl.uniform1i(actLoc.uUseSpineSpline, (m.key === "FullSkeleton206") ? 1 : 0);
    if (actLoc.uJointStress) gl.uniform1fv(actLoc.uJointStress, state.jointStressArr);
    const heatOn = (m.key === "FullSkeleton206" && state.showHeatmap &&
                    (state.activeTab === "loads" || state.loadPreset !== "none")) ? 1 : 0;
    if (actLoc.uShowHeatmap) gl.uniform1i(actLoc.uShowHeatmap, heatOn);
    gl.uniform1i(actLoc.uUseRig, m.rigged ? 1 : 0);
    gl.uniform3f(actLoc.uCamPos, camPos[0], camPos[1], camPos[2]);
    gl.uniform1f(actLoc.uAgeMorph, ageMorph);
    if (actLoc.uMode) gl.uniform1i(actLoc.uMode, state.renderMode);
    gl.uniform1i(actLoc.uSliceAxis, state.sliceAxis);
    gl.uniform1f(actLoc.uSliceVal, sliceVal);
    gl.uniform1f(actLoc.uSliceFlip, state.sliceFlip);
    if (actLoc.uRelief) gl.uniform1f(actLoc.uRelief, state.reliefStrength);
    if (actLoc.uPathoKind) gl.uniform1i(actLoc.uPathoKind, effPathoKind);
    if (actLoc.uPathoSev) gl.uniform1f(actLoc.uPathoSev, effPathoSev);
    gl.uniform1fv(actLoc.uPathoMask, effPathoMask);
    gl.uniform4f(actLoc.uHideToothPt, hideTooth[0], hideTooth[1], hideTooth[2], hideTooth[3]);

    for (const inst of instances) {
      state.lastModel = inst.model;
      state.lastJointMats = inst.rigData.mats;
      state.lastPatMats = inst.rigData.patMats || null;
      state.lastFingerMats = inst.rigData.fingerMats || null;
      state.lastSpineMats = inst.rigData.spineMats || null;
      state.lastSpineBounds = inst.rigData.spineBounds || null;
      state.lastSpineZ = inst.rigData.spineZ || 0;
      gl.uniformMatrix4fv(actLoc.uModel, false, inst.model);
      gl.uniformMatrix4fv(actLoc.uJointMats, false, inst.rigData.packed);
      gl.uniformMatrix4fv(actLoc.uSpineMats, false, inst.rigData.spinePacked);
      gl.uniform4fv(actLoc.uSpineBounds, inst.rigData.spineBounds);
      gl.uniform1f(actLoc.uSpineZ, inst.rigData.spineZ);
      gl.uniform1f(actLoc.uSexMorph, inst.sxMorph);
      gl.uniform3f(actLoc.uLesionCenter, inst.lesionRest[0], inst.lesionRest[1], inst.lesionRest[2]);
      if (actLoc.uHasCraniumSutures) gl.uniform1i(actLoc.uHasCraniumSutures, m.hasHeadPart ? 1 : 0);
      if (m.hasHeadPart && actLoc.uHeadCenter) {
        const sxm = inst.sxMorph;
        const hcx = m.headCtrF[0]*(1-sxm) + m.headCtrM[0]*sxm;
        const hcy = m.headCtrF[1]*(1-sxm) + m.headCtrM[1]*sxm;
        const hcz = m.headCtrF[2]*(1-sxm) + m.headCtrM[2]*sxm;
        gl.uniform3f(actLoc.uHeadCenter, hcx, hcy, hcz);
      }
      if (actLoc.uSkinPigment) {
        const skG = evalViewerGenotypeSkin(inst.sxMorph);
        gl.uniform4f(actLoc.uSkinPigment, skG.pigment[0], skG.pigment[1], skG.pigment[2], skG.pigment[3]);
        gl.uniform4f(actLoc.uSkinSurface, skG.surface[0], skG.surface[1], skG.surface[2], skG.surface[3]);
        gl.uniform4f(actLoc.uSkinFlags,   skG.flags[0],   skG.flags[1],   skG.flags[2],   skG.flags[3]);
        if (actLoc.uDiseaseSkin) gl.uniform4f(actLoc.uDiseaseSkin, skG.diseaseSkin[0], skG.diseaseSkin[1], skG.diseaseSkin[2], skG.diseaseSkin[3]);
        if (actLoc.uDiseaseFace) gl.uniform4f(actLoc.uDiseaseFace, skG.diseaseFace[0], skG.diseaseFace[1], skG.diseaseFace[2], skG.diseaseFace[3]);
        if (actLoc.uIrisColor)  gl.uniform4f(actLoc.uIrisColor,  skG.irisColor[0],  skG.irisColor[1],  skG.irisColor[2],  skG.irisColor[3]);
        if (actLoc.uIrisParams) gl.uniform4f(actLoc.uIrisParams, skG.irisParams[0], skG.irisParams[1], skG.irisParams[2], skG.irisParams[3]);
        if (actLoc.uPupilState) {
          const pLive = evalViewerPupilState(skG.age, true);
          gl.uniform4f(actLoc.uPupilState, pLive.shader[0], pLive.shader[1], pLive.shader[2], pLive.shader[3]);
        }
        if (actLoc.uFaceMarks)  gl.uniform4f(actLoc.uFaceMarks,  skG.faceMarks[0],  skG.faceMarks[1],  skG.faceMarks[2],  skG.faceMarks[3]);
        if (actLoc.uHairColor)  gl.uniform4f(actLoc.uHairColor,  skG.hairColor[0],  skG.hairColor[1],  skG.hairColor[2],  skG.hairColor[3]);
        if (actLoc.uHairParams) gl.uniform4f(actLoc.uHairParams, skG.hairParams[0], skG.hairParams[1], skG.hairParams[2], skG.hairParams[3]);
      }
      emitMeshTriangles(inst.tumorOvs, inst.rigData, actLoc.uJointMats, actLoc.uUseRig, inst.hideMuscles, inst.sxMorph);
    }

    // ---- PASS 3 & 4: 2-Pass DICOM GSDF X-Ray Post-Pass OR Dual-Scale SSAO + Bloom + AgX + FXAA ----
    if (useXrayPipe) {
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(xrayPostProg);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.scCol);
      gl.uniform1i(xpLoc.uAccTex, 0);
      gl.uniform2f(xpLoc.uInvRes, 1.0 / canvas.width, 1.0 / canvas.height);
      gl.uniform1f(xpLoc.uHdrDecode, HDR_DECODE);
      gl.uniform1f(xpLoc.uExposure, state.exposure);
      gl.bindVertexArray(quadVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.depthMask(true);
    } else if (usePipeline) {
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
      gl.bindVertexArray(quadVao);

      const useSsao = (state.ssaoStrength > 0.01);
      if (useSsao) {
        const invProj = mat4Invert(proj);
        const rMicro = Math.max(0.014, Math.min(0.085, state.dist * 0.022));
        const rMacro = rMicro * 3.1;
        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.aoFboA);
        gl.viewport(0, 0, rts.aoW, rts.aoH);
        gl.useProgram(ssaoProg);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.scDepth); gl.uniform1i(aoLoc.uDepthTex, 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, rts.scNorm);  gl.uniform1i(aoLoc.uNormTex, 1);
        gl.uniformMatrix4fv(aoLoc.uProj, false, proj);
        gl.uniformMatrix4fv(aoLoc.uInvProj, false, invProj);
        gl.uniform2f(aoLoc.uTexelSize, 1.0 / rts.aoW, 1.0 / rts.aoH);
        gl.uniform1f(aoLoc.uRadiusMicro, rMicro);
        gl.uniform1f(aoLoc.uRadiusMacro, rMacro);
        gl.uniform1f(aoLoc.uStrength, state.ssaoStrength);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Separable Depth-Aware Bilateral Blur (H -> V)
        gl.useProgram(ssaoBlurProg);
        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.aoFboB);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.aoTexA); gl.uniform1i(aoBLoc.uAoTex, 0);
        gl.uniform2f(aoBLoc.uDir, 1.0 / rts.aoW, 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.aoFboA);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.aoTexB); gl.uniform1i(aoBLoc.uAoTex, 0);
        gl.uniform2f(aoBLoc.uDir, 0.0, 1.0 / rts.aoH);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      const useBloom = (state.gfxQuality === "ultra" && state.bloomStrength > 0.005);
      if (useBloom) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.bmFboA);
        gl.viewport(0, 0, rts.bmW, rts.bmH);
        gl.useProgram(bloomExtProg);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.scCol); gl.uniform1i(bmExtLoc.uColorTex, 0);
        gl.uniform1f(bmExtLoc.uHdrDecode, HDR_DECODE);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.useProgram(bloomBlurProg);
        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.bmFboB);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.bmTexA); gl.uniform1i(bmBLoc.uTex, 0);
        gl.uniform2f(bmBLoc.uDir, 1.0 / rts.bmW, 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, rts.bmFboA);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.bmTexB); gl.uniform1i(bmBLoc.uTex, 0);
        gl.uniform2f(bmBLoc.uDir, 0.0, 1.0 / rts.bmH);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // Final Composite onto Default Screen Backbuffer
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(postProg);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, rts.scCol);  gl.uniform1i(pLoc.uColorTex, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, rts.aoTexA); gl.uniform1i(pLoc.uAoTex, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, rts.bmTexA); gl.uniform1i(pLoc.uBloomTex, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, rts.scDepth); gl.uniform1i(pLoc.uDepthTex, 3);
      gl.uniform2f(pLoc.uInvRes, 1.0 / canvas.width, 1.0 / canvas.height);
      gl.uniform1f(pLoc.uHdrDecode, HDR_DECODE);
      gl.uniform1i(pLoc.uUseSsao, useSsao ? 1 : 0);
      gl.uniform1f(pLoc.uBloomStrength, useBloom ? state.bloomStrength : 0.0);
      gl.uniform1i(pLoc.uLightPreset, state.lightPreset);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.depthMask(true);
    }

    drawOverlay2D(mvp, m, scaleS);
  }
  requestAnimationFrame(frame);
}

// Mouse, Right-Click Dissection Menu & Keyboard Event Wiring
canvas.addEventListener("contextmenu", e => e.preventDefault());
document.getElementById("btn-show-all-pill").addEventListener("click", () => {
  state.hiddenParts.clear(); updateHiddenPill();
});
window.addEventListener("mousedown", e => {
  const cm = document.getElementById("ctx-menu");
  if (cm && cm.classList.contains("show") && !cm.contains(e.target)) closeContextMenu();
});
canvas.addEventListener("mousedown", e => {
  if (e.button === 0) { state.lDownX = e.clientX; state.lDownY = e.clientY; }
  if (e.button === 2) { state.rDownX = e.clientX; state.rDownY = e.clientY; }
  if (state.rulerMode && e.button === 0) {
    const hit = pickMeshPoint3D(e.clientX, e.clientY);
    if (hit) {
      if (state.rulerPts.length >= 2) state.rulerPts = [];
      state.rulerPts.push(hit);
    }
    return;
  }
  state.dragging = true;
  state.panning = (e.button === 2 || e.shiftKey);
  state.lastX = e.clientX; state.lastY = e.clientY;
});
window.addEventListener("mouseup", e => {
  const wasPan = state.panning;
  state.dragging = false;
  state.panning = false;
  if (e.button === 0 && !wasPan && e.target === canvas && !state.rulerMode && state.showEnthesisPins && state.lastEnthesisScreenPts.length > 0) {
    const moved = Math.hypot(e.clientX - state.lDownX, e.clientY - state.lDownY);
    if (moved < 5.0) {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let best = null, bestD = 14.0;
      for (const pt of state.lastEnthesisScreenPts) {
        const d = Math.hypot(pt.x - mx, pt.y - my) + (pt.front ? 0.0 : 5.0);
        if (d < bestD) { bestD = d; best = pt; }
      }
      if (best) {
        state.selectedEnthesisId = best.id;
        if (state.activeTab !== "enthesis") switchTab("enthesis");
        else renderEnthesisTab();
      }
    }
  }
  if (e.button === 2 && wasPan && e.target === canvas) {
    const moved = Math.hypot(e.clientX - state.rDownX, e.clientY - state.rDownY);
    if (moved < 5.0) {
      const hit = pickMeshPoint3D(e.clientX, e.clientY);
      openContextMenu(e.clientX, e.clientY, hit);
    }
  }
});
window.addEventListener("mousemove", e => {
  if (!state.dragging) return;
  const dx = e.clientX - state.lastX, dy = e.clientY - state.lastY;
  state.lastX = e.clientX; state.lastY = e.clientY;
  if (state.camMode === "fly") {
    state.flyYaw -= dx * 0.005;
    state.flyPitch = Math.max(-1.48, Math.min(1.48, state.flyPitch - dy * 0.005));
  } else if (state.panning) {
    state.targetPanX -= dx * 0.0022 * state.targetDist;
    state.targetPanY += dy * 0.0022 * state.targetDist;
  } else {
    state.targetYaw -= dx * 0.008;
    state.targetPitch = Math.max(-1.45, Math.min(1.45, state.targetPitch + dy * 0.008));
  }
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  if (state.camMode === "fly") {
    state.flySpeed = Math.max(0.15, Math.min(6.0, state.flySpeed * (1.0 - e.deltaY * 0.001)));
  } else {
    state.targetDist = Math.max(0.35, Math.min(9.0, state.targetDist * (1.0 + e.deltaY * 0.001)));
  }
}, { passive: false });

window.addEventListener("keydown", e => {
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;
  if (["KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","ShiftLeft","ShiftRight","AltLeft","AltRight"].includes(e.code)) {
    state.keysDown.add(e.code);
  } else if (e.code === "Space") {
    e.preventDefault(); state.playing = !state.playing; if (state.activeTab === "pose") renderPoseTab();
  } else if (e.code === "KeyR") {
    resetCamera();
  } else if (e.code === "KeyO") {
    state.projMode = (state.projMode === "ortho") ? "persp" : "ortho";
    document.querySelectorAll("#proj-toggle button").forEach(b => b.classList.toggle("active", b.dataset.proj === state.projMode));
  } else if (e.key >= "1" && e.key <= "8") {
    const keys = Object.keys(POSE_PRESETS);
    const pk = keys[parseInt(e.key, 10) - 1];
    if (pk) applyPosePreset(pk);
  }
});
window.addEventListener("keyup", e => { state.keysDown.delete(e.code); });

// UI Toolbar & Slider Wiring
document.getElementById("right-tabs").addEventListener("click", e => {
  const b = e.target.closest("button"); if (b) switchTab(b.dataset.tab);
});
document.getElementById("sex-toggle").addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  state.sexMode = btn.dataset.sex;
  document.querySelectorAll("#sex-toggle button").forEach(b => b.classList.toggle("active", b === btn));
  state._lastCmpSig = "";
  if (state.sexMode === "female") { state.sexMorph = 0.0; document.getElementById("sex-slider").value = "0.0"; document.getElementById("sex-val").textContent = "0% F"; }
  else if (state.sexMode === "male") { state.sexMorph = 1.0; document.getElementById("sex-slider").value = "1.0"; document.getElementById("sex-val").textContent = "100% M"; }
  if (state.activeTab === "stats") renderStatsTab();
  if (state.activeTab === "conditions") renderConditionsTab();
  if (state.activeTab === "genotype") renderGenotypeTab();
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  updateHudBanner(state.currentMeshKey === "FullSkeleton206" ? { name: "Complete 206-Bone Rigged CT Skeleton" } : findBone(state.selectedBoneId));
});
document.getElementById("sex-slider").addEventListener("input", e => {
  state.sexMorph = parseFloat(e.target.value);
  if (state.sexMode === "compare" || state.sexMode === "quartet") { state.sexMode = state.sexMorph >= 0.5 ? "male" : "female"; state._lastCmpSig = ""; }
  document.querySelectorAll("#sex-toggle button").forEach(b =>
    b.classList.toggle("active", (b.dataset.sex === "female" && state.sexMorph < 0.5) || (b.dataset.sex === "male" && state.sexMorph >= 0.5))
  );
  const pct = Math.round(state.sexMorph * 100);
  document.getElementById("sex-val").textContent = pct <= 0 ? `${pct}% F` : `${pct}% M`;
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  if (state.activeTab === "stats") renderStatsTab();
  if (state.activeTab === "conditions") renderConditionsTab();
  if (state.activeTab === "genotype") renderGenotypeTab();
});
document.getElementById("age-slider").addEventListener("input", e => {
  state.ageYears = parseFloat(e.target.value);
  document.getElementById("age-val").textContent = `${Math.round(state.ageYears)} y`;
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  if (state.activeTab === "stats") renderStatsTab();
  if (state.activeTab === "conditions") renderConditionsTab();
  if (state.activeTab === "genotype") renderGenotypeTab();
});
document.getElementById("mode-toggle").addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  state.renderMode = parseInt(btn.dataset.mode, 10);
  document.querySelectorAll("#mode-toggle button").forEach(b => b.classList.toggle("active", b === btn));
  if (state.renderMode === 2) {
    if (state.sliceNorm >= 1.0) { state.sliceNorm = 0.04; document.getElementById("slice-slider").value = "0.04"; document.getElementById("slice-val").textContent = "52%"; }
  } else {
    state.sliceNorm = 1.05; document.getElementById("slice-slider").value = "1.05"; document.getElementById("slice-val").textContent = "Off";
  }
});
document.getElementById("btn-ligaments").addEventListener("click", e => {
  state.showLigaments = !state.showLigaments;
  e.currentTarget.classList.toggle("active", state.showLigaments);
});
document.getElementById("btn-muscles").addEventListener("click", e => {
  state.showMuscles = !state.showMuscles;
  e.currentTarget.classList.toggle("active", state.showMuscles);
});
document.getElementById("btn-fascia").addEventListener("click", e => {
  state.showFascia = !state.showFascia;
  e.currentTarget.classList.toggle("active", state.showFascia);
});
document.getElementById("btn-adipose").addEventListener("click", e => {
  state.showAdipose = !state.showAdipose;
  e.currentTarget.classList.toggle("active", state.showAdipose);
});
document.getElementById("btn-skin").addEventListener("click", e => {
  state.showSkin = !state.showSkin;
  e.currentTarget.classList.toggle("active", state.showSkin);
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  if (state.activeTab === "genotype") renderGenotypeTab();
  if (state.activeTab === "stats") renderStatsTab();
});
document.getElementById("btn-nerves").addEventListener("click", e => {
  state.showNerves = !state.showNerves;
  e.currentTarget.classList.toggle("active", state.showNerves);
});
document.getElementById("btn-organs").addEventListener("click", e => {
  state.showOrgans = !state.showOrgans;
  e.currentTarget.classList.toggle("active", state.showOrgans);
});
document.getElementById("btn-lungs").addEventListener("click", e => {
  state.showLungs = !state.showLungs;
  e.currentTarget.classList.toggle("active", state.showLungs);
});
document.getElementById("btn-liver").addEventListener("click", e => {
  state.showHepatobiliary = !state.showHepatobiliary;
  e.currentTarget.classList.toggle("active", state.showHepatobiliary);
});
document.getElementById("btn-gi").addEventListener("click", e => {
  state.showGI = !state.showGI;
  e.currentTarget.classList.toggle("active", state.showGI);
});
document.getElementById("btn-renal").addEventListener("click", e => {
  state.showRenal = !state.showRenal;
  e.currentTarget.classList.toggle("active", state.showRenal);
});
document.getElementById("btn-cns").addEventListener("click", e => {
  state.showCns = !state.showCns;
  e.currentTarget.classList.toggle("active", state.showCns);
});
document.getElementById("btn-endocrine").addEventListener("click", e => {
  state.showEndocrine = !state.showEndocrine;
  e.currentTarget.classList.toggle("active", state.showEndocrine);
});
document.getElementById("btn-lymph").addEventListener("click", e => {
  state.showLymph = !state.showLymph;
  e.currentTarget.classList.toggle("active", state.showLymph);
});
document.getElementById("btn-vessels").addEventListener("click", e => {
  state.showVessels = !state.showVessels;
  e.currentTarget.classList.toggle("active", state.showVessels);
});
document.getElementById("cam-mode-toggle").addEventListener("click", e => {
  const b = e.target.closest("button"); if (b) setCamMode(b.dataset.cmode);
});
document.getElementById("proj-toggle").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  state.projMode = b.dataset.proj;
  document.querySelectorAll("#proj-toggle button").forEach(x => x.classList.toggle("active", x === b));
});
document.getElementById("slice-axis").addEventListener("change", e => { state.sliceAxis = parseInt(e.target.value, 10); });
document.getElementById("slice-slider").addEventListener("input", e => {
  state.sliceNorm = parseFloat(e.target.value);
  document.getElementById("slice-val").textContent = state.sliceNorm >= 1.02 ? "Off" : `${Math.round((state.sliceNorm * 0.5 + 0.5) * 100)}%`;
});
document.getElementById("slice-flip").addEventListener("click", () => { state.sliceFlip *= -1.0; });
document.getElementById("slice-reset").addEventListener("click", () => {
  state.sliceNorm = 1.05; document.getElementById("slice-slider").value = "1.05"; document.getElementById("slice-val").textContent = "Off";
});
document.getElementById("rough-slider").addEventListener("input", e => { state.reliefStrength = parseFloat(e.target.value); });
document.getElementById("search-input").addEventListener("input", e => { state.searchText = e.target.value; renderBoneList(); });
document.getElementById("btn-ruler").addEventListener("click", toggleRuler);

document.querySelectorAll(".cam-btns button[data-cam]").forEach(btn => {
  btn.addEventListener("click", () => {
    const c = btn.dataset.cam;
    if (state.camMode === "fly") setCamMode("orbit");
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    if (c === "iso") { state.targetYaw = 0.42; state.targetPitch = 0.16; state.targetDist = 2.85; }
    else if (c === "front") { state.targetYaw = 0.0; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "back") { state.targetYaw = Math.PI; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "left") { state.targetYaw = Math.PI * 0.5; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "right") { state.targetYaw = -Math.PI * 0.5; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "top") { state.targetYaw = 0.0; state.targetPitch = 1.42; state.targetDist = 2.85; }
    else if (c === "full") {
      state.targetYaw = 0.24; state.targetPitch = 0.08; state.targetDist = 2.85;
      selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
      renderBoneList();
    }
  });
});

const APP_VERSION = "v181b";
const btnFastGpu = document.getElementById("btn-fast-gpu");
if (btnFastGpu) {
  btnFastGpu.classList.toggle("active", state.fastGpuMode);
  btnFastGpu.addEventListener("click", () => {
    state.fastGpuMode = !state.fastGpuMode;
    try { localStorage.setItem("bs_fast_gpu", state.fastGpuMode ? "1" : "0"); } catch (_) {}
    btnFastGpu.classList.toggle("active", state.fastGpuMode);
    const h = startProg(VS, state.fastGpuMode ? FS_LITE : FS, state.fastGpuMode ? "PBR_LITE" : "PBR");
    try {
      prog = finishProg(h);
      loc = getMainLocs(prog);
    } catch (e) {
      console.warn("Shader switch failed, keeping active program:", e);
    }
  });
}
const APP_BUILD_SHA = "__BS_BUILD_SHA__";
const APP_BUILD_TAG = (APP_BUILD_SHA && !APP_BUILD_SHA.startsWith("__BS_")) ? `${APP_VERSION} (${APP_BUILD_SHA})` : `${APP_VERSION} (local)`;
const LOADER_VQ = `?v=${APP_VERSION}`;
{
  const hv = document.getElementById("hdr-version");
  const lv = document.getElementById("load-ver-pill");
  const lf = document.getElementById("load-ver-foot");
  const bf = document.getElementById("load-build-foot");
  if (hv) hv.textContent = APP_VERSION;
  if (lv) lv.textContent = APP_BUILD_TAG;
  if (lf) lf.textContent = `Body Simulator ${APP_BUILD_TAG}`;
  if (bf) bf.textContent = "WebGL2 Studio · AGPL-3.0";
}
let loaderTimerId = null;
let loaderStartedAt = 0;
let loaderLastChunkAt = 0;
let loaderAbortCtrl = null;
let loaderPendingAction = null;
// Pending network waits (id -> {label, attempt, attempts, since, limitMs}); shown live by the loader ticker
// so a slow/hung CDN request can never look like a frozen page (elapsed clock + attempt counter always tick).
const loaderWaits = new Map();
let loaderWaitSeq = 0;
const FETCH_HEADER_TIMEOUT_MS = 20000;
const FETCH_MAX_ATTEMPTS = 3;
const DOWNLOAD_STALL_ABORT_S = 30;

function fmtDuration(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function fmtRate(bytesPerSec) {
  if (!isFinite(bytesPerSec) || bytesPerSec <= 0) return "--";
  if (bytesPerSec >= 1048576) return `${(bytesPerSec / 1048576).toFixed(2)} MiB/s`;
  return `${(bytesPerSec / 1024).toFixed(0)} KiB/s`;
}

function setLoaderStep(idx, status, metaText) {
  const el = document.getElementById(`lstep-${idx}`);
  const m = document.getElementById(`lstep-${idx}-m`);
  if (!el) return;
  el.className = `load-step ${status || ""}`;
  const ic = el.querySelector(".load-step-ic");
  if (ic) {
    ic.textContent = status === "done" ? "\u2713" : (status === "err" ? "!" : (status === "active" ? "\u25B6" : "\u2022"));
  }
  if (m && metaText !== undefined) m.textContent = metaText;
}

function showLoader(title, sub, allowCancel) {
  const ov = document.getElementById("loading-overlay");
  if (!ov) return;
  ov.classList.remove("hidden");
  document.getElementById("load-title").textContent = title;
  document.getElementById("load-sub").textContent = sub;
  document.getElementById("load-pct").textContent = "0%";
  document.getElementById("load-bar-fill").style.width = "2%";
  document.getElementById("load-bytes").textContent = "Preparing request...";
  document.getElementById("load-speed-eta").textContent = "Elapsed 00:00";
  document.getElementById("load-spin").className = "load-spin";
  document.getElementById("load-dot").className = "load-dot";
  document.getElementById("load-activity-txt").textContent = "Connecting to server...";
  const errBox = document.getElementById("load-err-box");
  errBox.className = "load-err-box";
  errBox.textContent = "";
  const acts = document.getElementById("load-actions");
  acts.className = allowCancel ? "load-actions show" : "load-actions";
  document.getElementById("load-retry-btn").style.display = "none";
  document.getElementById("load-cancel-btn").style.display = allowCancel ? "inline-block" : "none";
  loaderStartedAt = performance.now();
  loaderLastChunkAt = loaderStartedAt;
  loaderWaits.clear();
  startLoaderTicker();
}

// Live 2 Hz ticker that runs from the very first moment (before any byte arrives): elapsed clock plus a
// precise description of the oldest pending request, its attempt number and the time left before retry.
function startLoaderTicker() {
  if (loaderTimerId) clearInterval(loaderTimerId);
  loaderTimerId = setInterval(() => {
    const now = performance.now();
    const elapsedEl = document.getElementById("load-speed-eta");
    if (elapsedEl) elapsedEl.textContent = `Elapsed ${fmtDuration((now - loaderStartedAt) / 1000)}`;
    if (loaderWaits.size === 0) return;
    let oldest = null;
    loaderWaits.forEach(w => { if (!oldest || w.since < oldest.since) oldest = w; });
    const waitedS = (now - oldest.since) / 1000;
    const bytesEl = document.getElementById("load-bytes");
    if (bytesEl) {
      bytesEl.textContent = `Waiting for server: ${oldest.label} \u00B7 attempt ${oldest.attempt}/${oldest.attempts} \u00B7 ${waitedS.toFixed(0)}s / ${(oldest.limitMs / 1000).toFixed(0)}s`;
    }
    updateLoaderProgress(Math.min(3, 1 + waitedS * 0.1), undefined, undefined,
      waitedS > 6 ? "Server is slow to answer (GitHub Pages CDN may be redeploying). Auto-retrying..." : "Connecting to server...",
      waitedS > 6);
  }, 500);
}

// fetch() with a response-header timeout, bounded automatic retries with backoff and a cache-busting
// query on retries. 404 fails fast (callers use it to fall back .bsz -> .bin). Links the caller's cancel
// signal to the per-attempt controller and exposes it as `res.__bsCtrl` for stall aborts while streaming.
async function fetchWithRetry(url, label, opts) {
  const attempts = (opts && opts.attempts) || FETCH_MAX_ATTEMPTS;
  const limitMs = (opts && opts.timeoutMs) || FETCH_HEADER_TIMEOUT_MS;
  const outer = opts && opts.signal;
  let lastErr = null;
  for (let a = 1; a <= attempts; a++) {
    const ctrl = new AbortController();
    if (outer) {
      if (outer.aborted) { const e = new Error("Aborted"); e.name = "AbortError"; throw e; }
      outer.addEventListener("abort", () => ctrl.abort(), { once: true });
    }
    const waitId = ++loaderWaitSeq;
    loaderWaits.set(waitId, { label, attempt: a, attempts, since: performance.now(), limitMs });
    let timedOut = false;
    const tm = setTimeout(() => { timedOut = true; ctrl.abort(); }, limitMs);
    try {
      const target = a > 1 ? `${url}${url.includes("?") ? "&" : "?"}r=${Date.now()}` : url;
      const res = await fetch(target, { signal: ctrl.signal });
      clearTimeout(tm);
      loaderWaits.delete(waitId);
      if (res.ok) { res.__bsCtrl = ctrl; return res; }
      const err = new Error(`HTTP ${res.status} (${res.statusText || "Fetch failed"}) for ${url}`);
      err.httpStatus = res.status;
      if (res.status === 404 || res.status === 403) throw err;
      lastErr = err;
    } catch (e) {
      clearTimeout(tm);
      loaderWaits.delete(waitId);
      if (e && e.httpStatus === 404) throw e;
      if (outer && outer.aborted) throw e;
      if (e && e.httpStatus === 403) throw e;
      lastErr = timedOut
        ? new Error(`No response from server within ${(limitMs / 1000).toFixed(0)} s for ${label}`)
        : (e instanceof Error ? e : new Error(String(e)));
    }
    if (a < attempts) {
      const backoffMs = 1200 * a;
      updateLoaderProgress(undefined, undefined, undefined,
        `${label}: attempt ${a}/${attempts} failed (${lastErr && lastErr.message ? lastErr.message : "network error"}). Retrying in ${(backoffMs / 1000).toFixed(1)}s...`, true);
      await new Promise(r => setTimeout(r, backoffMs));
    }
  }
  throw new Error(`${lastErr && lastErr.message ? lastErr.message : "Network error"} (gave up after ${attempts} attempts)`);
}

function updateLoaderProgress(pct, bytesTxt, speedTxt, activityTxt, isWait) {
  const clamped = Math.max(0, Math.min(100, (typeof pct === "number" && isFinite(pct)) ? pct : 0));
  const elPct = document.getElementById("load-pct");
  const elBar = document.getElementById("load-bar-fill");
  if (typeof pct === "number" && isFinite(pct)) {
    if (elPct) elPct.textContent = `${Math.round(clamped)}%`;
    if (elBar) elBar.style.width = `${Math.max(2, clamped).toFixed(1)}%`;
  }
  if (bytesTxt !== undefined) document.getElementById("load-bytes").textContent = bytesTxt;
  if (speedTxt !== undefined) document.getElementById("load-speed-eta").textContent = speedTxt;
  if (activityTxt !== undefined) document.getElementById("load-activity-txt").textContent = activityTxt;
  const dot = document.getElementById("load-dot");
  if (dot) dot.className = isWait ? "load-dot wait" : "load-dot";
}

function showLoaderError(errMsg, retryFn, allowCancel) {
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  document.getElementById("load-spin").className = "load-spin err";
  document.getElementById("load-dot").className = "load-dot err";
  document.getElementById("load-activity-txt").textContent = `Loading paused due to an error (${APP_BUILD_TAG}).`;
  const verMsg = (typeof errMsg === "string" && errMsg.includes(APP_VERSION))
    ? errMsg
    : `[Body Simulator ${APP_BUILD_TAG}] ${errMsg}`;
  const errBox = document.getElementById("load-err-box");
  errBox.textContent = verMsg;
  errBox.className = "load-err-box show";
  document.getElementById("load-actions").className = "load-actions show";
  document.getElementById("load-retry-btn").style.display = "inline-block";
  document.getElementById("load-cancel-btn").style.display = allowCancel ? "inline-block" : "none";
  loaderPendingAction = retryFn;
  const hud = document.getElementById("hud-info");
  if (hud) hud.textContent = verMsg;
}

function hideLoader() {
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  document.getElementById("load-spin").className = "load-spin done";
  const ov = document.getElementById("loading-overlay");
  if (ov) ov.classList.add("hidden");
}

document.getElementById("load-retry-btn").addEventListener("click", () => {
  if (typeof loaderPendingAction === "function") loaderPendingAction();
});
document.getElementById("load-cancel-btn").addEventListener("click", () => {
  if (loaderAbortCtrl) { loaderAbortCtrl.abort(); loaderAbortCtrl = null; }
  hideLoader();
});

function nextFrame() {
  return new Promise(resolve => requestAnimationFrame(() => resolve()));
}

async function streamDecompressGzip(chunks, expectedRawBytes, onProgress) {
  const ds = new DecompressionStream("gzip");
  let srcIdx = 0;
  const srcStream = new ReadableStream({
    pull(controller) {
      if (srcIdx < chunks.length) {
        controller.enqueue(chunks[srcIdx++]);
      } else {
        controller.close();
      }
    }
  });
  const outReader = srcStream.pipeThrough(ds).getReader();
  const outChunks = [];
  let outTotal = 0;
  let lastUi = 0;
  while (true) {
    const { done, value } = await outReader.read();
    if (done) break;
    outChunks.push(value);
    outTotal += value.byteLength;
    const now = performance.now();
    if (now - lastUi > 60) {
      lastUi = now;
      if (onProgress) onProgress(outTotal, expectedRawBytes);
    }
  }
  if (onProgress) onProgress(outTotal, Math.max(outTotal, expectedRawBytes || 0));
  const merged = new Uint8Array(outTotal);
  let pos = 0;
  for (const c of outChunks) {
    merged.set(c, pos);
    pos += c.byteLength;
  }
  return merged.buffer;
}

async function fetchBinaryWithProgress(url, isGzip, expectedRawBytes, label, signal) {
  const res = await fetchWithRetry(url, label, { signal });
  let stalled = false;
  const total = parseInt(res.headers.get("Content-Length") || "0", 10);
  const hud = document.getElementById("hud-info");
  const dlStart = performance.now();
  loaderLastChunkAt = dlStart;
  let loaded = 0;
  let smoothRate = 0;
  let lastSampleT = dlStart;
  let lastSampleB = 0;

  if (loaderTimerId) clearInterval(loaderTimerId);
  loaderTimerId = setInterval(() => {
    const now = performance.now();
    const elapsedS = (now - loaderStartedAt) / 1000;
    const idleS = (now - loaderLastChunkAt) / 1000;
    if (idleS >= DOWNLOAD_STALL_ABORT_S && loaded < (total || Infinity) && res.__bsCtrl && !stalled) {
      stalled = true;
      res.__bsCtrl.abort();
    }
    const speedTxt = smoothRate > 0 && total > 0 && loaded < total
      ? `${fmtRate(smoothRate)} \u00B7 ETA ~${fmtDuration((total - loaded) / smoothRate)} \u00B7 ${fmtDuration(elapsedS)}`
      : `${fmtRate(smoothRate)} \u00B7 Elapsed ${fmtDuration(elapsedS)}`;
    if (idleS >= 4.0 && loaded < (total || Infinity)) {
      updateLoaderProgress(
        total > 0 ? (loaded / total) * 76 : 15,
        undefined,
        speedTxt,
        `Waiting for network CDN burst (last packet ${Math.floor(idleS)}s ago, still connected)...`,
        true
      );
    } else {
      document.getElementById("load-speed-eta").textContent = speedTxt;
    }
  }, 500);

  let chunks = [];
  if (!res.body || typeof res.body.getReader !== "function") {
    const buf = await res.arrayBuffer();
    chunks = [new Uint8Array(buf)];
    loaded = buf.byteLength;
  } else {
    const reader = res.body.getReader();
    let lastUiT = 0;
    while (true) {
      let rd;
      try {
        rd = await reader.read();
      } catch (e) {
        if (stalled) throw new Error(`Download stalled: no data for ${DOWNLOAD_STALL_ABORT_S} s at ${(loaded / 1048576).toFixed(1)} MiB (network or CDN issue). Press Retry.`);
        throw e;
      }
      const { done, value } = rd;
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      loaderLastChunkAt = now;
      const dt = (now - lastSampleT) / 1000;
      if (dt >= 0.4) {
        const instRate = (loaded - lastSampleB) / dt;
        smoothRate = smoothRate > 0 ? (smoothRate * 0.65 + instRate * 0.35) : instRate;
        lastSampleT = now;
        lastSampleB = loaded;
      }
      if (now - lastUiT >= 80 || (total > 0 && loaded >= total)) {
        lastUiT = now;
        const mb = (loaded / 1048576).toFixed(1);
        const dlPct = total > 0 ? Math.min(100, (loaded * 100) / total) : 0;
        const totStr = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MiB (${Math.round(dlPct)}%)` : " MiB";
        const avgRate = loaded / Math.max(0.1, (now - dlStart) / 1000);
        const rateUse = smoothRate > 0 ? smoothRate : avgRate;
        const etaStr = (total > 0 && rateUse > 1024) ? ` \u00B7 ETA ~${fmtDuration((total - loaded) / rateUse)}` : "";
        const elapsedStr = fmtDuration((now - loaderStartedAt) / 1000);
        setLoaderStep(1, "active", `${mb}${total > 0 ? ` / ${(total / 1048576).toFixed(1)} MiB` : " MiB"}`);
        updateLoaderProgress(
          total > 0 ? (dlPct * 0.76) : Math.min(72, 10 + (loaded / 1048576) * 2),
          `Downloaded ${mb}${totStr}`,
          `${fmtRate(rateUse)}${etaStr} \u00B7 ${elapsedStr}`,
          `Streaming ${label}... (${chunks.length} packets received)`,
          false
        );
        if (hud) hud.innerHTML = `<strong>Downloading ${label}...</strong> ${mb}${totStr} &middot; ${fmtRate(rateUse)}`;
      }
    }
  }
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  setLoaderStep(1, "done", `${(loaded / 1048576).toFixed(1)} MiB`);

  const first = chunks.length > 0 ? chunks[0] : new Uint8Array(0);
  const isGzipBytes = (first.byteLength >= 2 && first[0] === 0x1f && first[1] === 0x8b);
  if ((isGzip || isGzipBytes) && isGzipBytes) {
    setLoaderStep(2, "active", "Streaming...");
    updateLoaderProgress(
      78,
      `Decompressing ${(loaded / 1048576).toFixed(1)} MiB gzip archive...`,
      `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
      "Streaming gzip decompression via Web Streams API...",
      false
    );
    if (hud) hud.innerHTML = `<strong>Decompressing ${label}...</strong>`;
    await nextFrame();
    const rawBuf = await streamDecompressGzip(chunks, expectedRawBytes, (doneB, expB) => {
      const frac = expB > 0 ? Math.min(1, doneB / expB) : 0.5;
      const pct = 78 + frac * 16;
      const dMb = (doneB / 1048576).toFixed(1);
      const eMb = expB > 0 ? ` / ${(expB / 1048576).toFixed(1)} MiB` : " MiB";
      setLoaderStep(2, "active", `${dMb}${eMb}`);
      updateLoaderProgress(
        pct,
        `Decompressed ${dMb}${eMb}`,
        `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
        "Unpacking quantized 16-bit CT vertices & morph targets...",
        false
      );
    });
    setLoaderStep(2, "done", `${(rawBuf.byteLength / 1048576).toFixed(1)} MiB`);
    return rawBuf;
  }

  setLoaderStep(2, "done", "Raw binary");
  const merged = new Uint8Array(loaded);
  let pos = 0;
  for (const c of chunks) { merged.set(c, pos); pos += c.byteLength; }
  return merged.buffer;
}

async function ensureBundleLoaded(binFile, opts) {
  if (state.meshBins.has(binFile)) return state.meshBins.get(binFile);
  if (state.bundlePromises.has(binFile)) return state.bundlePromises.get(binFile);
  const isLocalTools = window.location.pathname.includes("/tools/osteology_viewer/");
  const useCompressed = !isLocalTools && (typeof DecompressionStream === "function");
  const bszName = binFile.replace(/\.bin$/i, ".bsz");
  const primaryUrl = useCompressed ? `./data/${bszName}${LOADER_VQ}` : `./data/${binFile}${LOADER_VQ}`;
  const rawFallbackUrl = `./data/${binFile}${LOADER_VQ}`;
  const bundleInfo = (state.meshIndex && state.meshIndex.bundles && state.meshIndex.bundles[binFile]) || null;
  const expectedRaw = bundleInfo ? bundleInfo.raw_bytes : 0;
  const label = (opts && opts.label) || binFile;

  const p = (async () => {
    loaderAbortCtrl = new AbortController();
    let buf = null;
    try {
      buf = await fetchBinaryWithProgress(primaryUrl, useCompressed, expectedRaw, label, loaderAbortCtrl.signal);
    } catch (err) {
      if (err && err.name === "AbortError") throw err;
      // Only fall back from `.bsz` to raw `.bin` if `.bsz` returned 404 (e.g. local http.server without gzip)!
      if (useCompressed && err && err.httpStatus === 404) {
        buf = await fetchBinaryWithProgress(rawFallbackUrl, false, expectedRaw, label, loaderAbortCtrl.signal);
      } else {
        throw err;
      }
    } finally {
      loaderAbortCtrl = null;
    }
    state.meshBins.set(binFile, buf);
    if (binFile === "osteology_full.bin" || !state.meshBin) state.meshBin = buf;
    return buf;
  })();
  state.bundlePromises.set(binFile, p);
  try {
    return await p;
  } catch (err) {
    state.bundlePromises.delete(binFile);
    throw err;
  }
}

async function loadBundleAndSelect(binFile, meshKey, boneObj) {
  const viewName = (boneObj && boneObj.name) || meshKey;
  showLoader(
    `Loading Regional View: ${viewName}`,
    "Downloading 51 isolated regional & single-bone CT views (cached once loaded)...",
    true
  );
  setLoaderStep(0, "done", "Cached");
  setLoaderStep(1, "active", "Connecting...");
  setLoaderStep(2, "", "Waiting");
  setLoaderStep(3, "", "Waiting");
  try {
    await ensureBundleLoaded(binFile, { label: "51 Regional CT Views" });
    setLoaderStep(3, "active", "Uploading VBOs...");
    updateLoaderProgress(96, "Uploading WebGL2 GPU buffers...", undefined, `Decoding ${viewName}...`, false);
    await nextFrame();
    selectMeshKey(meshKey, boneObj);
    setLoaderStep(3, "done", "Ready");
    updateLoaderProgress(100, "Complete!", undefined, `${viewName} ready.`, false);
    updateLoadedBytesBadge();
    hideLoader();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    setLoaderStep(1, "err", "Failed");
    showLoaderError(`Failed to load ${binFile}: ${err && err.message ? err.message : String(err)}`,
                    () => loadBundleAndSelect(binFile, meshKey, boneObj), true);
  }
}

function updateLoadedBytesBadge() {
  if (!state.meshIndex) return;
  let loadedBytes = 0;
  state.meshBins.forEach(b => { loadedBytes += b.byteLength; });
  const hasReg = state.meshBins.has("osteology_regions.bin");
  const extraTag = hasReg ? "All 52 Views" : "Full Body Ready \u00B7 51 Regions On-Demand";
  document.getElementById("hud-fps").innerHTML =
    `${extraTag} &middot; 20-Joint GPU Rig (${(loadedBytes / 1048576).toFixed(1)} MiB)`;
}

window.addEventListener("error", ev => {
  const ov = document.getElementById("loading-overlay");
  if (ov && !ov.classList.contains("hidden")) {
    showLoaderError(`Startup error: ${ev.message || "Unexpected runtime error"}`, () => location.reload(), false);
  }
});

async function init() {
  showLoader(
    "Loading Body Simulator 3D Atlas",
    "Progressive 2-stage loader: Full Body Quartet first (~27 MiB) with parallel GPU shader compile",
    false
  );
  setLoaderStep(0, "active", "Fetching JSON...");
  setLoaderStep(1, "", "Waiting");
  setLoaderStep(2, "", "Waiting");
  setLoaderStep(3, "", "Parallel compile");
  try {
    const isLocalTools = window.location.pathname.includes("/tools/osteology_viewer/");
    const atlasUrl = isLocalTools
      ? `../../research/osteology_206_reference_atlas.json${LOADER_VQ}`
      : `./osteology_206_reference_atlas.json${LOADER_VQ}`;
    setLoaderStep(0, "active", "Requesting 3 files...");
    // Start metadata fetches FIRST at t=0ms, then kick off background parallel WebGL2 shader compilation
    // so the 91 KB PBR shader compiles concurrently with the 27 MB BSZ download instead of freezing startup!
    const metaPromise = Promise.all([
      fetchWithRetry(atlasUrl, "clinical atlas JSON"),
      fetchWithRetry(`./data/osteology_meshes_index.json${LOADER_VQ}`, "52-view mesh index"),
      fetchWithRetry(`./data/entheses_atlas.json${LOADER_VQ}`, "entheses atlas", { attempts: 1, timeoutMs: 12000 }).catch(() => null),
    ]);
    await nextFrame();
    kickoffShadersAsync();
    const [atlasRes, idxRes, entRes] = await metaPromise;
    setLoaderStep(0, "active", "Parsing JSON...");
    updateLoaderProgress(3, "Metadata received, parsing...", undefined, "Parsing clinical atlas \u0026 mesh index...", false);
    if (!atlasRes.ok || !idxRes.ok) {
      throw new Error(`Metadata HTTP error (atlas=${atlasRes.status}, index=${idxRes.status}). Run tools/osteology_viewer/launch_viewer.sh locally.`);
    }
    state.atlas = await atlasRes.json();
    state.meshIndex = await idxRes.json();
    if (entRes && entRes.ok) {
      try { state.enthesisAtlas = await entRes.json(); } catch (_) {}
    }
    setLoaderStep(0, "done", `${state.meshIndex.meshes.length} views`);
    updateLoaderProgress(4, "Atlas metadata loaded", `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`, "Starting Full Body 3D mesh download...", false);

    const fullRec = state.meshIndex.meshes.find(m => m.key === "FullSkeleton206");
    const startupBin = (fullRec && fullRec.bin_file) || state.meshIndex.binary_file || "osteology_full.bin";
    await ensureBundleLoaded(startupBin, { label: "Full Body Quartet (1.48M tris)" });

    setLoaderStep(3, "active", "Finalizing shaders & VBOs...");
    await waitForShadersReady();
    updateLoaderProgress(
      97,
      "Decoding 20-joint GPU rig & uploading 1.81M triangles to WebGL2...",
      `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
      "Compiling geometry buffers & initial Quartet pose...",
      false
    );
    await nextFrame();

    updateLoadedBytesBadge();

    const regions = ["All", ...new Set(state.atlas.bones.map(b => b.region))];
    const rf = document.getElementById("region-filters");
    rf.innerHTML = regions.map(r => `<button class="${r === "All" ? "active" : ""}" data-r="${r}">${r}</button>`).join("");
    rf.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.regionFilter = btn.dataset.r;
        rf.querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
        renderBoneList();
      });
    });

    // Launch directly onto the Complete 206-Bone Rigged CT Skeleton so poses & camera shine immediately!
    selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    if (typeof updateContainmentPill === "function") updateContainmentPill();
    const contBtn = document.getElementById("btn-containment-inspect");
    if (contBtn) {
      contBtn.addEventListener("click", () => {
        if (typeof switchTab === "function") switchTab("stats");
      });
    }
    renderPoseTab();
    renderAtlasTab(findBone("os_pubis"));
    renderBoneList();
    setLoaderStep(3, "done", "Ready");
    updateLoaderProgress(100, "All 4 Quartet bodies ready!", `Loaded in ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`, "Rendering WebGL2 scene...", false);
    requestAnimationFrame(frame);
    setTimeout(hideLoader, 160);
  } catch (err) {
    let failedStep = 1;
    for (let si = 3; si >= 0; --si) {
      const el = document.getElementById(`lstep-${si}`);
      if (el && el.classList.contains("active")) { failedStep = si; break; }
    }
    setLoaderStep(failedStep, "err", "Error");
    showLoaderError(`[${APP_BUILD_TAG}] ${String(err && err.message ? err.message : err)}`, () => init(), false);
  }
}
init();
