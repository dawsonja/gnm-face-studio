/**
 * Pure-JS GNM-v4 OpenXR Forward-Pass Solver, 3D Landmark Identity Fitter,
 * Procedural Identity Generator, and OBJ Mesh Exporter.
 */

export function eulerYXZToAxisAngle(pitch, yaw, roll, out, offset) {
  const nz = (pitch !== 0 ? 1 : 0) + (yaw !== 0 ? 1 : 0) + (roll !== 0 ? 1 : 0);
  if (nz === 0) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    return;
  }
  if (nz === 1) {
    out[offset] = pitch;
    out[offset + 1] = yaw;
    out[offset + 2] = roll;
    return;
  }

  const hx = pitch * 0.5;
  const hy = yaw * 0.5;
  const hz = roll * 0.5;
  const cx = Math.cos(hx), sx = Math.sin(hx);
  const cy = Math.cos(hy), sy = Math.sin(hy);
  const cz = Math.cos(hz), sz = Math.sin(hz);

  let qw = cy * cx * cz + sy * sx * sz;
  let qx = cy * sx * cz + sy * cx * sz;
  let qy = sy * cx * cz - cy * sx * sz;
  let qz = cy * cx * sz - sy * sx * cz;

  if (qw < 0) {
    qw = -qw; qx = -qx; qy = -qy; qz = -qz;
  }
  const sinHalf = Math.sqrt(qx * qx + qy * qy + qz * qz);
  if (sinHalf < 1e-8) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    return;
  }
  const factor = (2.0 * Math.atan2(sinHalf, qw)) / sinHalf;
  out[offset] = qx * factor;
  out[offset + 1] = qy * factor;
  out[offset + 2] = qz * factor;
}

export async function loadGNMModel(onProgress) {
  onProgress?.(0.05, 'Loading GNM-v4 metadata...');
  const metaRes = await fetch('/gnm_v4_meta.json');
  if (!metaRes.ok) throw new Error('Failed to load GNM-v4 metadata');
  const meta = await metaRes.json();

  onProgress?.(0.12, 'Downloading GNM-v4 3D head basis...');
  const binRes = await fetch('/gnm_v4_openxr.bin');
  if (!binRes.ok) throw new Error('Failed to load GNM-v4 binary weights');

  const contentLength = Number(binRes.headers.get('Content-Length')) || 6900000;
  let arrayBuffer;

  if (binRes.body && binRes.body.getReader) {
    const reader = binRes.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      const frac = Math.min(0.92, 0.12 + 0.78 * (received / contentLength));
      onProgress?.(frac, `Downloading GNM-v4 weights (${(received / 1048576).toFixed(1)} MB)...`);
    }
    const merged = new Uint8Array(received);
    let pos = 0;
    for (const chunk of chunks) {
      merged.set(chunk, pos);
      pos += chunk.byteLength;
    }
    arrayBuffer = merged.buffer;
  } else {
    arrayBuffer = await binRes.arrayBuffer();
  }

  onProgress?.(0.95, 'Initializing 17,821-vertex solver...');
  const solver = new GNMSolver(meta, arrayBuffer);
  onProgress?.(1.0, 'GNM-v4 ready');
  return solver;
}

function sliceView(buffer, sec, TypedArrayCtor) {
  return new TypedArrayCtor(
    buffer,
    sec.offset,
    sec.byteLength / TypedArrayCtor.BYTES_PER_ELEMENT
  );
}

function unpackSparse(scales, counts, indicesFlat, deltasFlat) {
  const numModes = counts.length;
  const out = new Array(numModes);
  let cursor = 0;
  for (let k = 0; k < numModes; k++) {
    const cnt = counts[k];
    const s = scales[k];
    const indices = indicesFlat.subarray(cursor, cursor + cnt);
    const deltas = new Float32Array(cnt * 3);
    const dBase = cursor * 3;
    for (let i = 0; i < cnt * 3; i++) {
      deltas[i] = deltasFlat[dBase + i] * s;
    }
    out[k] = { count: cnt, indices, deltas };
    cursor += cnt;
  }
  return out;
}

export class GNMSolver {
  constructor(meta, buffer) {
    this.meta = meta;
    const S = meta.sections;

    this.numVertices = meta.numVertices;
    this.numJoints = meta.numJoints;
    this.numIdentity = meta.numIdentity;
    this.numExpression = meta.numExpression;
    this.fitModes = meta.fitModes;
    this.numLandmarks = meta.numLandmarks;
    this.jointParentIndices = Int32Array.from(meta.jointParentIndices);
    this.expressionNames = meta.expressionNames;
    this.identityNames = meta.identityNames;

    this.expressionIndex = new Map();
    meta.expressionNames.forEach((n, i) => this.expressionIndex.set(n, i));

    this.templateVertices = sliceView(buffer, S.templateVertices, Float32Array);
    this.skinTriangles = sliceView(buffer, S.skinTriangles, Uint16Array);
    this.innerTriangles = sliceView(buffer, S.innerTriangles, Uint16Array);
    this.corneaTriangles = sliceView(buffer, S.corneaTriangles, Uint16Array);
    this.partIds = sliceView(buffer, S.partIds, Uint8Array);
    this.templateJointPositions = sliceView(buffer, S.templateJointPositions, Float32Array);
    this.jointIdentityBasis = sliceView(buffer, S.jointIdentityBasis, Float32Array);
    this.lmkTemplate = sliceView(buffer, S.lmkTemplate, Float32Array);
    this.lmkIdBasis = sliceView(buffer, S.lmkIdBasis, Float32Array);

    const sw = sliceView(buffer, S.skinningWeights, Float32Array);
    const V = this.numVertices;
    const J = this.numJoints;
    this.skinningWeightsInterleaved = new Float32Array(V * J);
    for (let v = 0; v < V; v++) {
      const base = v * J;
      for (let j = 0; j < J; j++) {
        this.skinningWeightsInterleaved[base + j] = sw[j * V + v];
      }
    }

    this.identitySparse = unpackSparse(
      sliceView(buffer, S.idScales, Float32Array),
      sliceView(buffer, S.idCounts, Uint32Array),
      sliceView(buffer, S.idIndices, Uint16Array),
      sliceView(buffer, S.idDeltas, Int16Array)
    );
    this.expressionSparse = unpackSparse(
      sliceView(buffer, S.exprScales, Float32Array),
      sliceView(buffer, S.exprCounts, Uint32Array),
      sliceView(buffer, S.exprIndices, Uint16Array),
      sliceView(buffer, S.exprDeltas, Int16Array)
    );

    // Pre-allocated zero-GC scratch buffers
    this.bindVerts = new Float32Array(V * 3);
    this.posedVerts = new Float32Array(V * 3);
    this.vertexNormals = new Float32Array(V * 3);
    this.bindJoints = new Float32Array(J * 3);
    this.localR = new Float32Array(J * 9);
    this.worldR = new Float32Array(J * 9);
    this.worldT = new Float32Array(J * 3);
    this.skinT = new Float32Array(J * 3);

    // Combined triangles for smooth normal accumulation
    this.allVisibleTris = new Uint16Array(
      this.skinTriangles.length + this.innerTriangles.length + this.corneaTriangles.length
    );
    this.allVisibleTris.set(this.skinTriangles, 0);
    this.allVisibleTris.set(this.innerTriangles, this.skinTriangles.length);
    this.allVisibleTris.set(
      this.corneaTriangles,
      this.skinTriangles.length + this.innerTriangles.length
    );

    // Pre-cache upper cranium vertex indices for instant real-time headwear fitting
    const bandList = [];
    const topList = [];
    for (let v = 0; v < V; v++) {
      if (this.partIds[v] !== 0) continue;
      const y = this.templateVertices[v * 3 + 1];
      if (y >= 0.340 && y <= 0.365) bandList.push(v);
      if (y >= 0.382) topList.push(v);
    }
    this.hatBandVerts = Uint16Array.from(bandList);
    this.crownTopVerts = Uint16Array.from(topList);
  }

  /**
   * Computes current bind-pose cranium measurements relative to the head joint (joint 1),
   * allowing accessories like hats to auto-tailor to any morphed or scanned GNM-v4 identity.
   */
  getCraniumFit() {
    const bv = this.bindVerts;
    const band = this.hatBandVerts;
    let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9, sumY = 0;
    for (let i = 0; i < band.length; i++) {
      const o = band[i] * 3;
      const x = bv[o], y = bv[o + 1], z = bv[o + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      sumY += y;
    }
    const tops = this.crownTopVerts;
    let maxY = -1e9;
    for (let i = 0; i < tops.length; i++) {
      const y = bv[tops[i] * 3 + 1];
      if (y > maxY) maxY = y;
    }

    const headJx = this.bindJoints[3];
    const headJy = this.bindJoints[4];
    const headJz = this.bindJoints[5];

    const bandY = band.length > 0 ? sumY / band.length : 0.352;
    const rx = (maxX - minX) * 0.5;
    const rz = (maxZ - minZ) * 0.5;
    const cx = (minX + maxX) * 0.5;
    const cz = (minZ + maxZ) * 0.5;

    return {
      rx,
      rz,
      localX: cx - headJx,
      localY: bandY - headJy,
      localZ: cz - headJz,
      crownClearance: maxY - bandY,
    };
  }

  evaluate(identity, expression, rotations, translation) {
    const V = this.numVertices;
    const J = this.numJoints;
    const bindVerts = this.bindVerts;
    const posedVerts = this.posedVerts;
    const bindJoints = this.bindJoints;

    // 1. V_B = T + sum(beta_i * I_i) + sum(phi_j * E_j)
    bindVerts.set(this.templateVertices);

    if (identity) {
      const idLen = Math.min(identity.length, this.numIdentity);
      for (let k = 0; k < idLen; k++) {
        const w = identity[k];
        if (Math.abs(w) < 1e-6) continue;
        const comp = this.identitySparse[k];
        const idx = comp.indices;
        const del = comp.deltas;
        const cnt = comp.count;
        for (let i = 0; i < cnt; i++) {
          const v3 = idx[i] * 3;
          const d3 = i * 3;
          bindVerts[v3] += w * del[d3];
          bindVerts[v3 + 1] += w * del[d3 + 1];
          bindVerts[v3 + 2] += w * del[d3 + 2];
        }
      }
    }

    if (expression) {
      const exLen = Math.min(expression.length, this.numExpression);
      for (let k = 0; k < exLen; k++) {
        const w = expression[k];
        if (Math.abs(w) < 1e-5) continue;
        const comp = this.expressionSparse[k];
        const idx = comp.indices;
        const del = comp.deltas;
        const cnt = comp.count;
        for (let i = 0; i < cnt; i++) {
          const v3 = idx[i] * 3;
          const d3 = i * 3;
          bindVerts[v3] += w * del[d3];
          bindVerts[v3 + 1] += w * del[d3 + 1];
          bindVerts[v3 + 2] += w * del[d3 + 2];
        }
      }
    }

    // 2. J_B = J + sum(beta_i * Q_i)
    bindJoints.set(this.templateJointPositions);
    if (identity) {
      const idLen = Math.min(identity.length, this.numIdentity);
      const qBasis = this.jointIdentityBasis;
      const jStride = J * 3;
      for (let k = 0; k < idLen; k++) {
        const w = identity[k];
        if (Math.abs(w) < 1e-6) continue;
        const base = k * jStride;
        for (let m = 0; m < jStride; m++) {
          bindJoints[m] += w * qBasis[base + m];
        }
      }
    }

    let hasPose = false;
    if (rotations) {
      for (let i = 0; i < J * 3; i++) {
        if (Math.abs(rotations[i]) > 1e-6) {
          hasPose = true;
          break;
        }
      }
    }
    const tx = translation ? translation[0] : 0;
    const ty = translation ? translation[1] : 0;
    const tz = translation ? translation[2] : 0;
    if (!hasPose && tx === 0 && ty === 0 && tz === 0) {
      for (let j = 0; j < J; j++) {
        const r = j * 9;
        this.worldR[r] = 1; this.worldR[r + 1] = 0; this.worldR[r + 2] = 0;
        this.worldR[r + 3] = 0; this.worldR[r + 4] = 1; this.worldR[r + 5] = 0;
        this.worldR[r + 6] = 0; this.worldR[r + 7] = 0; this.worldR[r + 8] = 1;
      }
      this.worldT.set(bindJoints);
      posedVerts.set(bindVerts);
      return posedVerts;
    }

    // 3. Rodrigues axis-angle -> 3x3 local rotation matrices
    const localR = this.localR;
    for (let j = 0; j < J; j++) {
      const rOff = j * 9;
      const ax = rotations ? rotations[j * 3] : 0;
      const ay = rotations ? rotations[j * 3 + 1] : 0;
      const az = rotations ? rotations[j * 3 + 2] : 0;
      const normSq = ax * ax + ay * ay + az * az;
      if (normSq < 1e-12) {
        localR[rOff] = 1; localR[rOff + 1] = 0; localR[rOff + 2] = 0;
        localR[rOff + 3] = 0; localR[rOff + 4] = 1; localR[rOff + 5] = 0;
        localR[rOff + 6] = 0; localR[rOff + 7] = 0; localR[rOff + 8] = 1;
      } else {
        const angle = Math.sqrt(normSq);
        const invA = 1.0 / angle;
        const ux = ax * invA;
        const uy = ay * invA;
        const uz = az * invA;
        const s = Math.sin(angle);
        const c = Math.cos(angle);
        const omc = 1.0 - c;

        localR[rOff] = c + ux * ux * omc;
        localR[rOff + 1] = ux * uy * omc - uz * s;
        localR[rOff + 2] = ux * uz * omc + uy * s;
        localR[rOff + 3] = uy * ux * omc + uz * s;
        localR[rOff + 4] = c + uy * uy * omc;
        localR[rOff + 5] = uy * uz * omc - ux * s;
        localR[rOff + 6] = uz * ux * omc - uy * s;
        localR[rOff + 7] = uz * uy * omc + ux * s;
        localR[rOff + 8] = c + uz * uz * omc;
      }
    }

    // 4. Forward kinematics along [-1, 0, 1, 1]
    const worldR = this.worldR;
    const worldT = this.worldT;
    const skinT = this.skinT;
    const parents = this.jointParentIndices;

    for (let m = 0; m < 9; m++) worldR[m] = localR[m];
    worldT[0] = bindJoints[0] + tx;
    worldT[1] = bindJoints[1] + ty;
    worldT[2] = bindJoints[2] + tz;

    for (let j = 1; j < J; j++) {
      const p = parents[j];
      const pR = p * 9;
      const jR = j * 9;
      const pT = p * 3;
      const jT = j * 3;

      const a00 = worldR[pR], a01 = worldR[pR + 1], a02 = worldR[pR + 2];
      const a10 = worldR[pR + 3], a11 = worldR[pR + 4], a12 = worldR[pR + 5];
      const a20 = worldR[pR + 6], a21 = worldR[pR + 7], a22 = worldR[pR + 8];

      const b00 = localR[jR], b01 = localR[jR + 1], b02 = localR[jR + 2];
      const b10 = localR[jR + 3], b11 = localR[jR + 4], b12 = localR[jR + 5];
      const b20 = localR[jR + 6], b21 = localR[jR + 7], b22 = localR[jR + 8];

      worldR[jR] = a00 * b00 + a01 * b10 + a02 * b20;
      worldR[jR + 1] = a00 * b01 + a01 * b11 + a02 * b21;
      worldR[jR + 2] = a00 * b02 + a01 * b12 + a02 * b22;
      worldR[jR + 3] = a10 * b00 + a11 * b10 + a12 * b20;
      worldR[jR + 4] = a10 * b01 + a11 * b11 + a12 * b21;
      worldR[jR + 5] = a10 * b02 + a11 * b12 + a12 * b22;
      worldR[jR + 6] = a20 * b00 + a21 * b10 + a22 * b20;
      worldR[jR + 7] = a20 * b01 + a21 * b11 + a22 * b21;
      worldR[jR + 8] = a20 * b02 + a21 * b12 + a22 * b22;

      const dx = bindJoints[jT] - bindJoints[pT];
      const dy = bindJoints[jT + 1] - bindJoints[pT + 1];
      const dz = bindJoints[jT + 2] - bindJoints[pT + 2];

      worldT[jT] = worldT[pT] + a00 * dx + a01 * dy + a02 * dz;
      worldT[jT + 1] = worldT[pT + 1] + a10 * dx + a11 * dy + a12 * dz;
      worldT[jT + 2] = worldT[pT + 2] + a20 * dx + a21 * dy + a22 * dz;
    }

    for (let j = 0; j < J; j++) {
      const r = j * 9;
      const t = j * 3;
      const jx = bindJoints[t], jy = bindJoints[t + 1], jz = bindJoints[t + 2];
      skinT[t] = worldT[t] - (worldR[r] * jx + worldR[r + 1] * jy + worldR[r + 2] * jz);
      skinT[t + 1] = worldT[t + 1] - (worldR[r + 3] * jx + worldR[r + 4] * jy + worldR[r + 5] * jz);
      skinT[t + 2] = worldT[t + 2] - (worldR[r + 6] * jx + worldR[r + 7] * jy + worldR[r + 8] * jz);
    }

    // 5. Unrolled Linear Blend Skinning for J = 4
    const weights = this.skinningWeightsInterleaved;
    const r0_00 = worldR[0], r0_01 = worldR[1], r0_02 = worldR[2],
      r0_10 = worldR[3], r0_11 = worldR[4], r0_12 = worldR[5],
      r0_20 = worldR[6], r0_21 = worldR[7], r0_22 = worldR[8],
      t0_0 = skinT[0], t0_1 = skinT[1], t0_2 = skinT[2];
    const r1_00 = worldR[9], r1_01 = worldR[10], r1_02 = worldR[11],
      r1_10 = worldR[12], r1_11 = worldR[13], r1_12 = worldR[14],
      r1_20 = worldR[15], r1_21 = worldR[16], r1_22 = worldR[17],
      t1_0 = skinT[3], t1_1 = skinT[4], t1_2 = skinT[5];
    const r2_00 = worldR[18], r2_01 = worldR[19], r2_02 = worldR[20],
      r2_10 = worldR[21], r2_11 = worldR[22], r2_12 = worldR[23],
      r2_20 = worldR[24], r2_21 = worldR[25], r2_22 = worldR[26],
      t2_0 = skinT[6], t2_1 = skinT[7], t2_2 = skinT[8];
    const r3_00 = worldR[27], r3_01 = worldR[28], r3_02 = worldR[29],
      r3_10 = worldR[30], r3_11 = worldR[31], r3_12 = worldR[32],
      r3_20 = worldR[33], r3_21 = worldR[34], r3_22 = worldR[35],
      t3_0 = skinT[9], t3_1 = skinT[10], t3_2 = skinT[11];

    for (let v = 0, v3 = 0, v4 = 0; v < V; v++, v3 += 3, v4 += 4) {
      const vx = bindVerts[v3];
      const vy = bindVerts[v3 + 1];
      const vz = bindVerts[v3 + 2];

      const w0 = weights[v4];
      const w1 = weights[v4 + 1];
      const w2 = weights[v4 + 2];
      const w3 = weights[v4 + 3];

      let ox = 0, oy = 0, oz = 0;
      if (w0 !== 0) {
        ox += w0 * (r0_00 * vx + r0_01 * vy + r0_02 * vz + t0_0);
        oy += w0 * (r0_10 * vx + r0_11 * vy + r0_12 * vz + t0_1);
        oz += w0 * (r0_20 * vx + r0_21 * vy + r0_22 * vz + t0_2);
      }
      if (w1 !== 0) {
        ox += w1 * (r1_00 * vx + r1_01 * vy + r1_02 * vz + t1_0);
        oy += w1 * (r1_10 * vx + r1_11 * vy + r1_12 * vz + t1_1);
        oz += w1 * (r1_20 * vx + r1_21 * vy + r1_22 * vz + t1_2);
      }
      if (w2 !== 0) {
        ox += w2 * (r2_00 * vx + r2_01 * vy + r2_02 * vz + t2_0);
        oy += w2 * (r2_10 * vx + r2_11 * vy + r2_12 * vz + t2_1);
        oz += w2 * (r2_20 * vx + r2_21 * vy + r2_22 * vz + t2_2);
      }
      if (w3 !== 0) {
        ox += w3 * (r3_00 * vx + r3_01 * vy + r3_02 * vz + t3_0);
        oy += w3 * (r3_10 * vx + r3_11 * vy + r3_12 * vz + t3_1);
        oz += w3 * (r3_20 * vx + r3_21 * vy + r3_22 * vz + t3_2);
      }

      posedVerts[v3] = ox;
      posedVerts[v3 + 1] = oy;
      posedVerts[v3 + 2] = oz;
    }

    return posedVerts;
  }

  computeNormals(verts = this.posedVerts) {
    const normals = this.vertexNormals;
    normals.fill(0);
    const tris = this.allVisibleTris;
    const len = tris.length;

    for (let i = 0; i < len; i += 3) {
      const a3 = tris[i] * 3;
      const b3 = tris[i + 1] * 3;
      const c3 = tris[i + 2] * 3;

      const abx = verts[b3] - verts[a3];
      const aby = verts[b3 + 1] - verts[a3 + 1];
      const abz = verts[b3 + 2] - verts[a3 + 2];

      const acx = verts[c3] - verts[a3];
      const acy = verts[c3 + 1] - verts[a3 + 1];
      const acz = verts[c3 + 2] - verts[a3 + 2];

      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;

      normals[a3] += nx; normals[a3 + 1] += ny; normals[a3 + 2] += nz;
      normals[b3] += nx; normals[b3 + 1] += ny; normals[b3 + 2] += nz;
      normals[c3] += nx; normals[c3 + 1] += ny; normals[c3 + 2] += nz;
    }

    const V3 = this.numVertices * 3;
    for (let i = 0; i < V3; i += 3) {
      const nx = normals[i], ny = normals[i + 1], nz = normals[i + 2];
      const invLen = 1.0 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1.0);
      normals[i] = nx * invLen;
      normals[i + 1] = ny * invLen;
      normals[i + 2] = nz * invLen;
    }

    return normals;
  }

  /**
   * Fits GNM-v4 identity coefficients from 68 3D facial landmarks (iBUG ordering)
   * using 3D similarity Procrustes alignment + Ridge-regularized least squares.
   */
  fitIdentityFromLandmarks68(userPts) {
    const N = this.numLandmarks; // 68
    const K = this.fitModes;     // 24
    const tmpl = this.lmkTemplate;
    const basis = this.lmkIdBasis;

    // Anchor weights: prioritize rigid interior landmarks (eyes, nose, brow) & jawline,
    // downweight inner lips which move with expression
    const w = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (i <= 16) w[i] = 0.85;       // jawline
      else if (i <= 26) w[i] = 0.75;  // brows
      else if (i <= 35) w[i] = 1.45;  // nose bridge & nostrils
      else if (i <= 47) w[i] = 1.40;  // eye corners & lids
      else if (i <= 59) w[i] = 0.65;  // outer lips
      else w[i] = 0.15;               // inner lips
    }

    // 1. Weighted centroids
    let wSum = 0;
    let ux = 0, uy = 0, uz = 0;
    let tx = 0, ty = 0, tz = 0;
    for (let i = 0; i < N; i++) {
      const wi = w[i];
      wSum += wi;
      ux += wi * userPts[i * 3];
      uy += wi * userPts[i * 3 + 1];
      uz += wi * userPts[i * 3 + 2];
      tx += wi * tmpl[i * 3];
      ty += wi * tmpl[i * 3 + 1];
      tz += wi * tmpl[i * 3 + 2];
    }
    ux /= wSum; uy /= wSum; uz /= wSum;
    tx /= wSum; ty /= wSum; tz /= wSum;

    // 2. Centered coordinates & isotropic scale ratio
    const Uc = new Float64Array(N * 3);
    const Tc = new Float64Array(N * 3);
    let uVar = 0, tVar = 0;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const dux = userPts[i3] - ux, duy = userPts[i3 + 1] - uy, duz = userPts[i3 + 2] - uz;
      const dtx = tmpl[i3] - tx, dty = tmpl[i3 + 1] - ty, dtz = tmpl[i3 + 2] - tz;
      Uc[i3] = dux; Uc[i3 + 1] = duy; Uc[i3 + 2] = duz;
      Tc[i3] = dtx; Tc[i3 + 1] = dty; Tc[i3 + 2] = dtz;
      const wi = w[i];
      uVar += wi * (dux * dux + duy * duy + duz * duz);
      tVar += wi * (dtx * dtx + dty * dty + dtz * dtz);
    }
    const scale = Math.sqrt(tVar / (uVar || 1e-9));

    // 3. Optimal 3D rotation R minimizing || R * (scale * Uc) - Tc || via 3x3 Horn quaternion / polar iteration
    const H = new Float64Array(9);
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const wi = w[i];
      const px = Uc[i3] * scale, py = Uc[i3 + 1] * scale, pz = Uc[i3 + 2] * scale;
      const qx = Tc[i3], qy = Tc[i3 + 1], qz = Tc[i3 + 2];
      // H = sum w_i * q_i * p_i^T
      H[0] += wi * qx * px; H[1] += wi * qx * py; H[2] += wi * qx * pz;
      H[3] += wi * qy * px; H[4] += wi * qy * py; H[5] += wi * qy * pz;
      H[6] += wi * qz * px; H[7] += wi * qz * py; H[8] += wi * qz * pz;
    }
    const R = polarRotation3x3(H);

    // 4. Residual in GNM template space: r = R * (scale * Uc) - Tc
    // Note: Z depth from monocular webcam is noisier than X/Y, so weight Z slightly lower
    const axisWeight = [1.0, 1.0, 0.42];
    const residual = new Float64Array(N * 3);
    let errSq = 0;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const px = Uc[i3] * scale, py = Uc[i3 + 1] * scale, pz = Uc[i3 + 2] * scale;
      const rx = R[0] * px + R[1] * py + R[2] * pz;
      const ry = R[3] * px + R[4] * py + R[5] * pz;
      const rz = R[6] * px + R[7] * py + R[8] * pz;
      residual[i3] = rx - Tc[i3];
      residual[i3 + 1] = ry - Tc[i3 + 1];
      residual[i3 + 2] = rz - Tc[i3 + 2];
      errSq += w[i] * (residual[i3] ** 2 + residual[i3 + 1] ** 2);
    }

    // 5. Solve (B^T W B + lambda * I) beta = B^T W residual
    // Regularization grows gently with mode index to prefer natural low-frequency shape first
    const A = new Float64Array(K * K);
    const rhs = new Float64Array(K);
    const stride = N * 3;

    for (let k = 0; k < K; k++) {
      const bk = k * stride;
      let rSum = 0;
      for (let i = 0; i < N; i++) {
        const wi = w[i];
        const i3 = i * 3;
        for (let c = 0; c < 3; c++) {
          const aw = wi * axisWeight[c];
          rSum += aw * basis[bk + i3 + c] * residual[i3 + c];
        }
      }
      rhs[k] = rSum;

      for (let j = k; j < K; j++) {
        const bj = j * stride;
        let dot = 0;
        for (let i = 0; i < N; i++) {
          const wi = w[i];
          const i3 = i * 3;
          for (let c = 0; c < 3; c++) {
            const aw = wi * axisWeight[c];
            dot += aw * basis[bk + i3 + c] * basis[bj + i3 + c];
          }
        }
        A[k * K + j] = dot;
        A[j * K + k] = dot;
      }

      // Tikhonov prior (GNM PCA coefficients are unit-variance std devs)
      const lambda = 0.00055 * (1.0 + 0.14 * k);
      A[k * K + k] += lambda;
    }

    const betaFit = solveLinearSystem(A, rhs, K);
    const fullIdentity = new Float32Array(this.numIdentity);

    // Soft-clamp each coefficient to realistic human bounds ([-2.5, 2.5] sigma)
    for (let k = 0; k < K; k++) {
      fullIdentity[k] = 2.5 * Math.tanh((betaFit[k] * 1.15) / 2.5);
    }

    const rmsMm = Math.sqrt(errSq / wSum) * 1000;
    return { identity: fullIdentity, rmsMm };
  }

  /**
   * Generates a distinct, anatomically realistic new GNM-v4 face identity.
   * If `avoidIdentity` is provided, encourages clear separation from it.
   */
  generateNewIdentity(avoidIdentity = null, strength = 1.0) {
    const id = new Float32Array(this.numIdentity);
    // Head modes (0..47)
    for (let k = 0; k < 48; k++) {
      const decay = k < 10 ? 1.15 : k < 24 ? 0.92 : 0.62;
      id[k] = gaussianRandom() * decay * strength;
    }
    // Eye modes (48..50)
    for (let k = 48; k < 51; k++) {
      id[k] = gaussianRandom() * 0.85 * strength;
    }
    // Teeth modes (51..56)
    for (let k = 51; k < this.numIdentity; k++) {
      id[k] = gaussianRandom() * 0.75 * strength;
    }

    // Push away from avoidIdentity on top 10 head modes so the new face feels genuinely new
    if (avoidIdentity) {
      let dot = 0, normA = 0;
      for (let k = 0; k < 12; k++) {
        dot += id[k] * avoidIdentity[k];
        normA += avoidIdentity[k] * avoidIdentity[k];
      }
      if (normA > 0.25 && dot > 0) {
        const proj = dot / normA;
        for (let k = 0; k < 12; k++) {
          id[k] -= 1.35 * proj * avoidIdentity[k];
        }
      }
    }

    for (let k = 0; k < this.numIdentity; k++) {
      id[k] = Math.max(-2.6, Math.min(2.6, id[k]));
    }
    return id;
  }

  exportOBJ(verts = this.posedVerts, normals = this.vertexNormals) {
    const lines = [
      '# GNM-v4 OpenXR Head Mesh',
      `# Vertices: ${this.numVertices}`,
      '',
    ];
    for (let v = 0; v < this.numVertices; v++) {
      const i = v * 3;
      lines.push(`v ${verts[i].toFixed(5)} ${verts[i + 1].toFixed(5)} ${verts[i + 2].toFixed(5)}`);
    }
    for (let v = 0; v < this.numVertices; v++) {
      const i = v * 3;
      lines.push(`vn ${normals[i].toFixed(5)} ${normals[i + 1].toFixed(5)} ${normals[i + 2].toFixed(5)}`);
    }
    lines.push('g skin');
    for (let i = 0; i < this.skinTriangles.length; i += 3) {
      const a = this.skinTriangles[i] + 1;
      const b = this.skinTriangles[i + 1] + 1;
      const c = this.skinTriangles[i + 2] + 1;
      lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
    }
    lines.push('g internal_anatomy');
    for (let i = 0; i < this.innerTriangles.length; i += 3) {
      const a = this.innerTriangles[i] + 1;
      const b = this.innerTriangles[i + 1] + 1;
      const c = this.innerTriangles[i + 2] + 1;
      lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
    }
    return lines.join('\n');
  }
}

function gaussianRandom() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Compute nearest proper 3x3 rotation matrix to M via Newton-Schulz polar decomposition
function polarRotation3x3(M) {
  // Normalize scale for fast convergence
  let frob = 0;
  for (let i = 0; i < 9; i++) frob += M[i] * M[i];
  const invF = frob > 1e-12 ? 1.0 / Math.sqrt(frob / 3.0) : 1.0;
  let R = new Float64Array(9);
  for (let i = 0; i < 9; i++) R[i] = M[i] * invF;

  for (let iter = 0; iter < 12; iter++) {
    const det =
      R[0] * (R[4] * R[8] - R[5] * R[7]) -
      R[1] * (R[3] * R[8] - R[5] * R[6]) +
      R[2] * (R[3] * R[7] - R[4] * R[6]);
    if (Math.abs(det) < 1e-12) {
      return Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
    const invDet = 1.0 / det;
    // R^{-T} = adj(R)^T / det = cofactor(R) / det
    const c00 = (R[4] * R[8] - R[5] * R[7]) * invDet;
    const c01 = -(R[3] * R[8] - R[5] * R[6]) * invDet;
    const c02 = (R[3] * R[7] - R[4] * R[6]) * invDet;
    const c10 = -(R[1] * R[8] - R[2] * R[7]) * invDet;
    const c11 = (R[0] * R[8] - R[2] * R[6]) * invDet;
    const c12 = -(R[0] * R[7] - R[1] * R[6]) * invDet;
    const c20 = (R[1] * R[5] - R[2] * R[4]) * invDet;
    const c21 = -(R[0] * R[5] - R[2] * R[3]) * invDet;
    const c22 = (R[0] * R[4] - R[1] * R[3]) * invDet;

    R[0] = 0.5 * (R[0] + c00); R[1] = 0.5 * (R[1] + c01); R[2] = 0.5 * (R[2] + c02);
    R[3] = 0.5 * (R[3] + c10); R[4] = 0.5 * (R[4] + c11); R[5] = 0.5 * (R[5] + c12);
    R[6] = 0.5 * (R[6] + c20); R[7] = 0.5 * (R[7] + c21); R[8] = 0.5 * (R[8] + c22);
  }
  return R;
}

function solveLinearSystem(A, b, n) {
  const M = new Float64Array(A);
  const x = new Float64Array(b);

  for (let i = 0; i < n; i++) {
    let maxRow = i;
    let maxVal = Math.abs(M[i * n + i]);
    for (let r = i + 1; r < n; r++) {
      const val = Math.abs(M[r * n + i]);
      if (val > maxVal) {
        maxVal = val;
        maxRow = r;
      }
    }
    if (maxRow !== i) {
      for (let c = i; c < n; c++) {
        const tmp = M[i * n + c];
        M[i * n + c] = M[maxRow * n + c];
        M[maxRow * n + c] = tmp;
      }
      const tmpB = x[i];
      x[i] = x[maxRow];
      x[maxRow] = tmpB;
    }

    const pivot = M[i * n + i] || 1e-12;
    for (let r = i + 1; r < n; r++) {
      const factor = M[r * n + i] / pivot;
      for (let c = i + 1; c < n; c++) {
        M[r * n + c] -= factor * M[i * n + c];
      }
      x[r] -= factor * x[i];
    }
  }

  for (let i = n - 1; i >= 0; i--) {
    let sum = x[i];
    for (let c = i + 1; c < n; c++) {
      sum -= M[i * n + c] * x[c];
    }
    x[i] = sum / (M[i * n + i] || 1e-12);
  }
  return x;
}
