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
 * Extracts head pitch, yaw, roll (radians) from MediaPipe's 4x4 facial transformation matrix.
 */
export function extractHeadEulerFromMatrix(mat4Data, mirror = true) {
  if (!mat4Data || mat4Data.length < 16) {
    return { pitch: 0, yaw: 0, roll: 0 };
  }
  // Column-major 4x4 matrix from MediaPipe:
  // r00=m[0], r10=m[1], r20=m[2], r01=m[4], r11=m[5], r21=m[6], r02=m[8], r12=m[9], r22=m[10]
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

  // Clamp to comfortable anatomical neck/head range and apply mirror sign
  const clamp = (v, lim) => Math.max(-lim, Math.min(lim, v));
  return {
    pitch: clamp(-pitch * 0.85, 0.55),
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
