/**
 * Bridges MediaPipe Face Landmarker outputs (52 ARKit blendshapes, 478 3D landmarks,
 * and facial transformation matrix) into GNM-v4 OpenXR expressions, joints, and 68 iBUG landmarks.
 */

// Exact MediaPipe 468 -> 68 iBUG landmark correspondence
export const MEDIAPIPE_TO_IBUG68 = [
  // Jawline 0..16 (subject right -> chin -> subject left)
  162, 234, 93, 58, 172, 136, 149, 148,
  152,
  377, 378, 365, 397, 288, 323, 454, 389,
  // Right eyebrow 17..21
  70, 63, 105, 66, 107,
  // Left eyebrow 22..26
  336, 296, 334, 293, 300,
  // Nose bridge 27..30
  168, 197, 5, 4,
  // Nose base 31..35
  75, 97, 2, 326, 305,
  // Right eye 36..41
  33, 160, 158, 133, 153, 144,
  // Left eye 42..47
  362, 385, 387, 263, 373, 380,
  // Outer lips 48..59
  61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
  // Inner lips 60..67
  78, 82, 13, 312, 308, 317, 14, 87,
];

/**
 * Extracts 68 3D points in GNM-compatible right-handed coordinates (+X subject left, +Y up, +Z forward).
 */
export function extractIbug68FromMediaPipe(landmarks, aspectRatio) {
  const out = new Float64Array(68 * 3);
  for (let i = 0; i < 68; i++) {
    const lm = landmarks[MEDIAPIPE_TO_IBUG68[i]];
    // MediaPipe: x in [0,1] left->right of image; y in [0,1] top->bottom; z scaled roughly like x
    out[i * 3] = lm.x - 0.5;
    out[i * 3 + 1] = -(lm.y - 0.5) / aspectRatio;
    out[i * 3 + 2] = -lm.z;
  }
  return out;
}

/**
 * Maps MediaPipe's 52 ARKit blendshape categories into GNM-v4's 68 OpenXR blendshapes
 * plus eye gaze angles (radians). Supports mirror mode (swaps L/R so avatar acts like a mirror).
 */
export function mapBlendshapesToGNM(categories, exprIndex, outExpr, mirror = true, intensity = 1.0) {
  outExpr.fill(0);
  const bs = Object.create(null);
  for (let i = 0; i < categories.length; i++) {
    bs[categories[i].categoryName] = categories[i].score;
  }

  const get = (name) => (bs[name] || 0) * intensity;
  const set = (gnmName, val) => {
    const idx = exprIndex.get(gnmName);
    if (idx !== undefined) {
      outExpr[idx] = Math.max(0, Math.min(1.25, val));
    }
  };

  // Helper that swaps L/R when mirroring
  const setLR = (base, leftVal, rightVal) => {
    if (mirror) {
      set(`${base}_l`, rightVal);
      set(`${base}_r`, leftVal);
    } else {
      set(`${base}_l`, leftVal);
      set(`${base}_r`, rightVal);
    }
  };

  // Brows
  setLR('brow_lowerer', get('browDownLeft'), get('browDownRight'));
  const browInner = get('browInnerUp');
  set('inner_brow_raiser_l', browInner);
  set('inner_brow_raiser_r', browInner);
  setLR('outer_brow_raiser', get('browOuterUpLeft'), get('browOuterUpRight'));

  // Cheeks & Nose
  const puff = get('cheekPuff');
  set('cheek_puff_l', puff);
  set('cheek_puff_r', puff);
  setLR('cheek_raiser', get('cheekSquintLeft'), get('cheekSquintRight'));
  setLR('nose_wrinkler', get('noseSneerLeft'), get('noseSneerRight'));

  // Eyes & Eyelids
  setLR('eyes_closed', get('eyeBlinkLeft'), get('eyeBlinkRight'));
  setLR('lid_tightener', get('eyeSquintLeft'), get('eyeSquintRight'));
  setLR('upper_lid_raiser', get('eyeWideLeft'), get('eyeWideRight'));

  // Subtle eyelid follow on gaze
  const lookUpL = get('eyeLookUpLeft'), lookUpR = get('eyeLookUpRight');
  const lookDownL = get('eyeLookDownLeft'), lookDownR = get('eyeLookDownRight');
  const lookInL = get('eyeLookInLeft'), lookOutL = get('eyeLookOutLeft');
  const lookInR = get('eyeLookInRight'), lookOutR = get('eyeLookOutRight');

  setLR('eyes_look_up', lookUpL * 0.5, lookUpR * 0.5);
  setLR('eyes_look_down', lookDownL * 0.65, lookDownR * 0.65);

  // Jaw
  set('jaw_drop', get('jawOpen') * 0.92);
  set('jaw_thrust', get('jawForward') * 0.85);
  if (mirror) {
    set('jaw_sideways_left', get('jawRight'));
    set('jaw_sideways_right', get('jawLeft'));
    set('mouth_left', get('mouthRight'));
    set('mouth_right', get('mouthLeft'));
  } else {
    set('jaw_sideways_left', get('jawLeft'));
    set('jaw_sideways_right', get('jawRight'));
    set('mouth_left', get('mouthLeft'));
    set('mouth_right', get('mouthRight'));
  }

  // Lips & Mouth
  setLR('lip_corner_puller', get('mouthSmileLeft'), get('mouthSmileRight'));
  setLR('lip_corner_depressor', get('mouthFrownLeft'), get('mouthFrownRight'));
  setLR('dimpler', get('mouthDimpleLeft'), get('mouthDimpleRight'));
  setLR('lip_stretcher', get('mouthStretchLeft'), get('mouthStretchRight'));
  setLR('lip_pressor', get('mouthPressLeft'), get('mouthPressRight'));
  setLR('lower_lip_depressor', get('mouthLowerDownLeft'), get('mouthLowerDownRight'));
  setLR('upper_lip_raiser', get('mouthUpperUpLeft'), get('mouthUpperUpRight'));

  const funnel = get('mouthFunnel') * 0.85;
  set('lip_funneler_lb', funnel);
  set('lip_funneler_lt', funnel);
  set('lip_funneler_rb', funnel);
  set('lip_funneler_rt', funnel);

  const pucker = get('mouthPucker') * 0.9;
  set('lip_pucker_l', pucker);
  set('lip_pucker_r', pucker);

  const rollLower = get('mouthRollLower') * 0.85;
  set('lip_suck_lb', rollLower);
  set('lip_suck_rb', rollLower);
  const rollUpper = get('mouthRollUpper') * 0.85;
  set('lip_suck_lt', rollUpper);
  set('lip_suck_rt', rollUpper);

  set('chin_raiser_b', get('mouthShrugLower') * 0.85);
  set('chin_raiser_t', get('mouthShrugUpper') * 0.85);
  set('lips_toward', get('mouthClose') * 0.9);

  // Compute eyeball gaze angles (radians) for GNM left_eye & right_eye joints
  const rawYaw = ((lookOutL - lookInL) + (lookInR - lookOutR)) * 0.5;
  const rawPitch = ((lookDownL + lookDownR) - (lookUpL + lookUpR)) * 0.5;
  const gazeYaw = (mirror ? -1 : 1) * Math.max(-0.42, Math.min(0.42, rawYaw * 0.52));
  const gazePitch = Math.max(-0.32, Math.min(0.32, rawPitch * 0.42));

  return { gazePitch, gazeYaw };
}

/**
 * Computes head pitch, yaw, roll (radians) and subtle translation (meters) directly
 * from MediaPipe's 3D landmarks in GNM-v4 right-handed coordinates (+X right on screen,
 * +Y up, +Z toward camera). Avoids any matrix row/column-major ambiguity.
 */
export function extractHeadPoseFromLandmarks(landmarks, aspectRatio = 4 / 3, mirror = true) {
  if (!landmarks || landmarks.length < 460) {
    return { pitch: 0, yaw: 0, roll: 0, tx: 0, ty: 0 };
  }

  // Convert normalized MediaPipe landmark to GNM-aligned right-handed 3D point
  const pt = (idx) => {
    const lm = landmarks[idx];
    return [lm.x - 0.5, -(lm.y - 0.5) / aspectRatio, -lm.z];
  };

  const pForehead = pt(10);   // top of forehead
  const pChin = pt(152);      // chin bottom
  const pRightCheek = pt(234); // subject right temple/tragus (smaller x in raw image)
  const pLeftCheek = pt(454);  // subject left temple/tragus (larger x in raw image)
  const pNose = pt(1);

  // Raw +X axis (subject right -> subject left) and +Y axis (chin -> forehead)
  let rx = pLeftCheek[0] - pRightCheek[0];
  let ry = pLeftCheek[1] - pRightCheek[1];
  let rz = pLeftCheek[2] - pRightCheek[2];
  const rLen = Math.hypot(rx, ry, rz) || 1;
  rx /= rLen; ry /= rLen; rz /= rLen;

  let ux = pForehead[0] - pChin[0];
  let uy = pForehead[1] - pChin[1];
  let uz = pForehead[2] - pChin[2];
  const uLen = Math.hypot(ux, uy, uz) || 1;
  ux /= uLen; uy /= uLen; uz /= uLen;

  // Forward axis (+Z toward camera) = right x up
  let fx = ry * uz - rz * uy;
  let fy = rz * ux - rx * uz;
  let fz = rx * uy - ry * ux;
  const fLen = Math.hypot(fx, fy, fz) || 1;
  fx /= fLen; fy /= fLen; fz /= fLen;

  const rawUpX = ux;
  const rawUpY = uy;

  // Re-orthogonalize up = forward x right so [R, U, F] is strictly orthonormal
  ux = fy * rz - fz * ry;
  uy = fz * rx - fx * rz;
  uz = fx * ry - fy * rx;

  const clamp = (v, lim) => Math.max(-lim, Math.min(lim, v));

  // Neutral human forehead sits slightly behind chin (~0.08 rad offset); subtract gently
  // When tilting head UP: nose (+Z) points UP => fy > 0 => GNM needs negative X-rotation => pitch < 0
  const rawPitch = -Math.asin(Math.max(-0.95, Math.min(0.95, fy))) + 0.08;
  // When turning nose right on mirrored screen: raw fx < 0 => GNM needs positive Y-rotation => yaw > 0
  const rawYaw = (mirror ? -1 : 1) * Math.atan2(fx, Math.max(0.15, fz));
  // When tilting top of head right on mirrored screen: raw rawUpX < 0 => GNM needs negative Z-rotation => roll < 0
  const rawRoll = (mirror ? 1 : -1) * Math.atan2(rawUpX, Math.max(0.15, rawUpY));

  // Subtle head translation so moving head up/down/left/right in camera frame follows naturally
  const tx = clamp((mirror ? -1 : 1) * pNose[0] * 0.14, 0.055);
  const ty = clamp(pNose[1] * 0.14, 0.055);

  return {
    pitch: clamp(rawPitch * 1.05, 0.58),
    yaw: clamp(rawYaw * 1.0, 0.72),
    roll: clamp(rawRoll * 0.95, 0.48),
    tx,
    ty,
  };
}

/**
 * Extracts head pitch, yaw, roll (radians) from MediaPipe's 4x4 facial transformation matrix.
 */
export function extractHeadEulerFromMatrix(mat4Data, mirror = true) {
  if (!mat4Data || mat4Data.length < 16) {
    return { pitch: 0, yaw: 0, roll: 0 };
  }
  const m00 = mat4Data[0], m10 = mat4Data[1], m20 = mat4Data[2];
  const m11 = mat4Data[5], m21 = mat4Data[6];
  const m22 = mat4Data[10];

  const sy = Math.sqrt(m00 * m00 + m10 * m10);
  let pitch, yaw, roll;
  if (sy > 1e-6) {
    pitch = Math.atan2(m21, m22);
    yaw = Math.atan2(-m20, sy);
    roll = Math.atan2(m10, m00);
  } else {
    pitch = Math.atan2(-mat4Data[9], m11);
    yaw = Math.atan2(-m20, sy);
    roll = 0;
  }

  const clamp = (v, lim) => Math.max(-lim, Math.min(lim, v));
  return {
    pitch: clamp(pitch * 0.85, 0.55),
    yaw: clamp((mirror ? 1 : -1) * yaw * 0.9, 0.72),
    roll: clamp((mirror ? -1 : 1) * roll * 0.85, 0.48),
  };
}

/**
 * Samples median natural skin color from cheek and forehead landmarks on the webcam frame.
 */
export function sampleSkinToneFromVideo(videoOrCanvas, landmarks) {
  const w = videoOrCanvas.videoWidth || videoOrCanvas.width;
  const h = videoOrCanvas.videoHeight || videoOrCanvas.height;
  if (!w || !h) return null;

  const sampleCanvas = document.createElement('canvas');
  sampleCanvas.width = 160;
  sampleCanvas.height = Math.max(90, Math.round((160 * h) / w));
  const ctx = sampleCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(videoOrCanvas, 0, 0, sampleCanvas.width, sampleCanvas.height);

  // Cheek & forehead landmark indices
  const probeIds = [50, 101, 118, 280, 330, 347, 10, 151, 9];
  const rs = [], gs = [], bs = [];

  for (const idx of probeIds) {
    const lm = landmarks[idx];
    if (!lm) continue;
    const px = Math.max(2, Math.min(sampleCanvas.width - 3, Math.round(lm.x * sampleCanvas.width)));
    const py = Math.max(2, Math.min(sampleCanvas.height - 3, Math.round(lm.y * sampleCanvas.height)));
    const data = ctx.getImageData(px - 2, py - 2, 5, 5).data;
    for (let i = 0; i < data.length; i += 4) {
      rs.push(data[i]);
      gs.push(data[i + 1]);
      bs.push(data[i + 2]);
    }
  }
  if (!rs.length) return null;

  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = Math.floor(rs.length / 2);

  // Gentle studio luminance normalization so dim webcams don't turn the 3D mesh black
  let r = rs[mid] / 255;
  let g = gs[mid] / 255;
  let b = bs[mid] / 255;
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  if (lum < 0.22) {
    const boost = 0.22 / (lum || 0.05);
    r = Math.min(0.95, r * boost);
    g = Math.min(0.95, g * boost);
    b = Math.min(0.95, b * boost);
  }
  const toHex = (c) => Math.round(Math.max(0, Math.min(255, c * 255))).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

// Inner lip contour loop in MediaPipe 468 topology
const INNER_LIP_LOOP = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
  308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

// Reusable tiny offscreen canvas for zero-allocation 60fps tongue analysis
let tongueCanvas = null;
let tongueCtx = null;

function pointInPolygon(px, py, polyX, polyY, n) {
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = polyX[i], yi = polyY[i];
    const xj = polyX[j], yj = polyY[j];
    const intersect = (yi > py) !== (yj > py) &&
      px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-7) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Detects live tongue protrusion and direction (out, left, right, up, down) from the
 * webcam frame by analyzing pink/red tissue inside the eroded inner-mouth opening and
 * protruding over the lower lip compared against local chin skin tone.
 */
export function detectTongueFromVideo(video, landmarks, jawOpen, mirror = true, sensitivity = 1.0) {
  const zero = { out: 0, left: 0, right: 0, up: 0, down: 0, cx: 0, cy: 0, detected: false };
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh || !landmarks) return zero;

  const lmL = landmarks[78];   // inner right corner
  const lmR = landmarks[308];  // inner left corner
  const lmTop = landmarks[13]; // upper inner lip center
  const lmBot = landmarks[14]; // lower inner lip center
  const lmOuterTop = landmarks[0];
  const lmOuterBot = landmarks[17];
  const lmChin = landmarks[199];

  const mouthWpx = Math.hypot((lmR.x - lmL.x) * vw, (lmR.y - lmL.y) * vh);
  const innerHpx = Math.hypot((lmBot.x - lmTop.x) * vw, (lmBot.y - lmTop.y) * vh);
  const openRatio = innerHpx / (mouthWpx || 1);

  // Gate: mouth must be visibly parted so closed pink lips never false-trigger
  if (openRatio < 0.085 && jawOpen < 0.13) {
    return zero;
  }

  // Crop bounding box covering mouth + upper chin in video pixel space
  const padX = mouthWpx * 0.25;
  const minX = Math.max(0, Math.floor(Math.min(lmL.x, lmR.x) * vw - padX));
  const maxX = Math.min(vw - 1, Math.ceil(Math.max(lmL.x, lmR.x) * vw + padX));
  const minY = Math.max(0, Math.floor(lmOuterTop.y * vh - mouthWpx * 0.08));
  const maxY = Math.min(vh - 1, Math.ceil(lmChin.y * vh));
  const cropW = maxX - minX;
  const cropH = maxY - minY;
  if (cropW < 12 || cropH < 10) return zero;

  const CW = 48;
  const CH = 40;
  if (!tongueCanvas) {
    tongueCanvas = document.createElement('canvas');
    tongueCanvas.width = CW;
    tongueCanvas.height = CH;
    tongueCtx = tongueCanvas.getContext('2d', { willReadFrequently: true });
  }
  tongueCtx.drawImage(video, minX, minY, cropW, cropH, 0, 0, CW, CH);
  const pixels = tongueCtx.getImageData(0, 0, CW, CH).data;

  // Map inner lip polygon to crop coordinates & shrink slightly inward (14%) to avoid lip edge
  const nPoly = INNER_LIP_LOOP.length;
  const polyX = new Float32Array(nPoly);
  const polyY = new Float32Array(nPoly);
  let cxPoly = 0, cyPoly = 0;
  for (let i = 0; i < nPoly; i++) {
    const lm = landmarks[INNER_LIP_LOOP[i]];
    const px = ((lm.x * vw - minX) / cropW) * CW;
    const py = ((lm.y * vh - minY) / cropH) * CH;
    polyX[i] = px;
    polyY[i] = py;
    cxPoly += px;
    cyPoly += py;
  }
  cxPoly /= nPoly;
  cyPoly /= nPoly;

  let polyMinX = CW, polyMaxX = 0, polyMinY = CH, polyMaxY = 0;
  for (let i = 0; i < nPoly; i++) {
    polyX[i] = cxPoly + (polyX[i] - cxPoly) * 0.86;
    polyY[i] = cyPoly + (polyY[i] - cyPoly) * 0.84;
    if (polyX[i] < polyMinX) polyMinX = polyX[i];
    if (polyX[i] > polyMaxX) polyMaxX = polyX[i];
    if (polyY[i] < polyMinY) polyMinY = polyY[i];
    if (polyY[i] > polyMaxY) polyMaxY = polyY[i];
  }

  // Measure local chin-side skin redness baseline from bottom-left & bottom-right corners of crop
  let skinRedSum = 0, skinCnt = 0;
  for (let y = CH - 8; y < CH - 1; y++) {
    for (let x = 1; x < 7; x++) {
      const o = (y * CW + x) * 4;
      skinRedSum += pixels[o] - 0.52 * pixels[o + 1] - 0.48 * pixels[o + 2];
      skinCnt++;
    }
    for (let x = CW - 7; x < CW - 1; x++) {
      const o = (y * CW + x) * 4;
      skinRedSum += pixels[o] - 0.52 * pixels[o + 1] - 0.48 * pixels[o + 2];
      skinCnt++;
    }
  }
  const skinRedBaseline = skinCnt > 0 ? skinRedSum / skinCnt : 16;

  // Sub-lip protrusion zone (between outer lower lip and upper chin, middle 56% of mouth width)
  const subMinX = Math.max(0, Math.floor(cxPoly - (polyMaxX - polyMinX) * 0.42));
  const subMaxX = Math.min(CW - 1, Math.ceil(cxPoly + (polyMaxX - polyMinX) * 0.42));
  const subMinY = Math.max(0, Math.floor(((lmOuterBot.y * vh - minY) / cropH) * CH));
  const subMaxY = Math.min(CH - 2, Math.ceil(subMinY + (CH - subMinY) * 0.65));

  // Scan inner-mouth opening + sub-lip protrusion zone
  let innerCount = 0;
  let innerScoreSum = 0;
  let subCount = 0;
  let subScoreSum = 0;
  let wSum = 0, wxSum = 0, wySum = 0;

  // Sensitivity scales thresholds slightly (default 1.0)
  const sens = Math.max(0.5, Math.min(1.8, sensitivity));
  const redFloor = 21 / Math.sqrt(sens);
  const satFloor = 0.21 / Math.sqrt(sens);

  const yStart = Math.max(0, Math.floor(polyMinY));
  const yEnd = Math.min(CH - 1, Math.ceil(polyMaxY));
  const xStart = Math.max(0, Math.floor(polyMinX));
  const xEnd = Math.min(CW - 1, Math.ceil(polyMaxX));

  for (let y = yStart; y <= yEnd; y++) {
    for (let x = xStart; x <= xEnd; x++) {
      if (!pointInPolygon(x + 0.5, y + 0.5, polyX, polyY, nPoly)) continue;
      innerCount++;
      const o = (y * CW + x) * 4;
      const r = pixels[o], g = pixels[o + 1], b = pixels[o + 2];
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const redEx = r - 0.52 * g - 0.48 * b;
      const sat = (r - Math.min(g, b)) / (r || 1);

      // Must be brighter than dark throat shadow, redder/pinker than white teeth
      if (r > 68 && luma > 44 && r > g + 14 && r > b + 12 && g >= b * 0.66) {
        const pRed = Math.max(0, Math.min(1, (redEx - redFloor) / 26));
        const pLuma = Math.max(0, Math.min(1, (luma - 44) / 38));
        const pSat = Math.max(0, Math.min(1, (sat - satFloor) / 0.16));
        const score = pRed * pLuma * pSat;
        if (score > 0.05) {
          innerScoreSum += score;
          wSum += score;
          wxSum += score * (x + 0.5);
          wySum += score * (y + 0.5);
        }
      }
    }
  }

  // Check protrusion over lower lip onto chin area (strong indicator of sticking tongue far out)
  const subRedFloor = Math.max(24, skinRedBaseline + 16 / Math.sqrt(sens));
  for (let y = subMinY; y <= subMaxY; y++) {
    for (let x = subMinX; x <= subMaxX; x++) {
      subCount++;
      const o = (y * CW + x) * 4;
      const r = pixels[o], g = pixels[o + 1], b = pixels[o + 2];
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const redEx = r - 0.52 * g - 0.48 * b;
      const sat = (r - Math.min(g, b)) / (r || 1);
      if (r > 72 && luma > 46 && redEx > subRedFloor && sat > satFloor && r > g + 18) {
        const pSub = Math.max(0, Math.min(1, (redEx - subRedFloor) / 22));
        subScoreSum += pSub;
        const w = pSub * 1.4;
        wSum += w;
        wxSum += w * (x + 0.5);
        wySum += w * (y + 0.5);
      }
    }
  }

  const innerFill = innerCount > 4 ? innerScoreSum / innerCount : 0;
  const subFill = subCount > 4 ? subScoreSum / subCount : 0;

  // Combine inner mouth pink fill + lower-lip protrusion with clean deadzone
  const combined = (innerFill * 1.45 + subFill * 2.6) * sens;
  const deadzone = 0.17;
  const out = Math.max(0, Math.min(1.15, (combined - deadzone) * 2.5));

  if (out < 0.04 || wSum < 0.1) {
    return zero;
  }

  // Weighted centroid of detected tongue pixels in crop space
  const tCx = wxSum / wSum;
  const tCy = wySum / wSum;
  const halfW = Math.max(4, (polyMaxX - polyMinX) * 0.5);
  const halfH = Math.max(3, (polyMaxY - polyMinY) * 0.5);

  const dx = Math.max(-1, Math.min(1, (tCx - cxPoly) / (halfW * 0.72)));
  const dy = Math.max(-1, Math.min(1, (tCy - cyPoly) / (halfH * 0.85)));

  // GNM-v4 convention: tongue_left = +X (right side of screen), tongue_right = -X (left side of screen)
  const dirX = mirror ? -dx : dx;
  const steerGain = Math.min(1, out * 1.15);

  const left = dirX > 0.12 ? Math.min(1.0, (dirX - 0.12) * 1.35 * steerGain) : 0;
  const right = dirX < -0.12 ? Math.min(1.0, (-dirX - 0.12) * 1.35 * steerGain) : 0;
  const up = dy < -0.18 ? Math.min(0.95, (-dy - 0.18) * 1.25 * steerGain) : 0;
  const down = (dy > 0.15 || subFill > 0.12)
    ? Math.min(0.95, Math.max((dy - 0.15) * 1.15, subFill * 2.0) * steerGain)
    : 0;

  // Normalized [0,1] video coordinates of detected tongue tip for PiP visual feedback
  const normCx = (minX + (tCx / CW) * cropW) / vw;
  const normCy = (minY + (tCy / CH) * cropH) / vh;

  return { out, left, right, up, down, cx: normCx, cy: normCy, detected: true };
}

