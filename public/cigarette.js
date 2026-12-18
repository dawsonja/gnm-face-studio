/**
 * Procedurally sculpted 3D Cigarette prop with:
 * - True inner-mouth lip-seam anchoring (filter tucked deep inside mouth behind lips)
 * - Real-time 3D soft lip-wrapping deformation directly on GNM-v4's posed upper/lower lip
 *   vertices so the lips organically part and cradle the cylinder (and release when jaw opens!)
 * - Procedural cork-speckle filter, ringed paper, flaky ash, pulsing ember, and world-space smoke
 */

// Exact GNM-v4 TRUE inner lip parting seam vertex pairs (y ≈ 232mm, verified from upper_lip / lower_lip groups)
export const MOUTH_ANCHORS = {
  left: {
    label: 'Right Side',
    upperVert: 4639,
    lowerVert: 4635,
    yawDeg: 16,
    pitchDeg: 7,   // slight relaxed droop (+X rotation tilts +Z down)
  },
  center: {
    label: 'Center',
    upperVert: 12275,
    lowerVert: 12281,
    yawDeg: 0,
    pitchDeg: 5,
  },
  right: {
    label: 'Left Side',
    upperVert: 10767,
    lowerVert: 10763,
    yawDeg: -16,
    pitchDeg: 7,
  },
};

function createSoftSmokeTexture(THREE) {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(225, 228, 235, 0.52)');
  grad.addColorStop(0.45, 'rgba(205, 210, 220, 0.22)');
  grad.addColorStop(1.0, 'rgba(190, 195, 205, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createCorkTexture(THREE) {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#cf8d48';
  ctx.fillRect(0, 0, 64, 64);
  for (let i = 0; i < 180; i++) {
    const x = (i * 37) % 64;
    const y = (i * 53) % 64;
    ctx.fillStyle = i % 3 === 0 ? 'rgba(242, 195, 130, 0.45)' : 'rgba(148, 86, 36, 0.32)';
    ctx.fillRect(x, y, 2 + (i % 3), 1 + (i % 2));
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function createPaperTexture(THREE) {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#efece4';
  ctx.fillRect(0, 0, 64, 64);
  // Subtle horizontal cigarette paper ribs
  ctx.fillStyle = 'rgba(195, 190, 180, 0.26)';
  for (let y = 0; y < 64; y += 3) {
    ctx.fillRect(0, y, 64, 1);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function createAshTexture(THREE) {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#8b8884';
  ctx.fillRect(0, 0, 64, 64);
  for (let i = 0; i < 240; i++) {
    const x = (i * 29) % 64;
    const y = (i * 47) % 64;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(42, 40, 39, 0.65)' : 'rgba(218, 215, 210, 0.55)';
    ctx.fillRect(x, y, 2 + (i % 3), 2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

/**
 * Pre-computes mouth-region vertex indices classified cleanly into upper lip/skin
 * vs lower lip/skin using GNM-v4's jaw_drop expression delta.
 */
function buildMouthWrapCache(solver) {
  const jawIdx = solver.expressionIndex.get('jaw_drop');
  const jawDy = new Float32Array(solver.numVertices);
  if (jawIdx !== undefined) {
    const comp = solver.expressionSparse[jawIdx];
    for (let i = 0; i < comp.count; i++) {
      jawDy[comp.indices[i]] = comp.deltas[i * 3 + 1];
    }
  }

  const tv = solver.templateVertices;
  const indices = [];
  const isLowerFlags = [];
  const influenceWeights = [];

  for (let v = 0; v < solver.numVertices; v++) {
    const p = solver.partIds[v];
    // Include outer lips (1), mouth skin (0), and inner mouth sock (9)
    if (p !== 0 && p !== 1 && p !== 9) continue;
    const x = tv[v * 3];
    const y = tv[v * 3 + 1];
    const z = tv[v * 3 + 2];
    if (Math.abs(x) > 0.036 || y < 0.208 || y > 0.252 || z < 0.104) continue;

    // Sharp anatomical boundary: lower lip moves -25..-30mm on jaw_drop, upper moves -1..-5mm
    const isLower = jawDy[v] < -0.012 ? 1 : 0;

    // Full wrap weight on lips (1) and mouth_sock (9), smooth falloff into surrounding skin (0)
    let weight = 1.0;
    if (p === 0) {
      const distFromSeamY = Math.abs(y - 0.232);
      weight = Math.max(0, 1.0 - distFromSeamY / 0.018);
      weight = weight * weight * (3 - 2 * weight); // smoothstep
    }
    if (weight < 0.02) continue;

    indices.push(v);
    isLowerFlags.push(isLower);
    influenceWeights.push(weight);
  }

  return {
    count: indices.length,
    indices: Uint16Array.from(indices),
    isLower: Uint8Array.from(isLowerFlags),
    weights: Float32Array.from(influenceWeights),
  };
}

export function createCigaretteRig(THREE) {
  const rootGroup = new THREE.Group();
  const cigGroup = new THREE.Group();
  rootGroup.add(cigGroup);

  const stick = new THREE.Group();
  cigGroup.add(stick);

  const R = 0.0035; // Sleek realistic 7.0 mm cigarette diameter

  // 1. Cork filter tucked DEEP INSIDE the mouth (-20 mm behind seam -> +15 mm visible)
  //    So the butt end is hidden behind the lips & teeth, never poking out in front of the lip!
  const filterLen = 0.035;
  const filterGeo = new THREE.CylinderGeometry(R, R * 0.96, filterLen, 22);
  filterGeo.rotateX(Math.PI / 2);
  filterGeo.translate(0, 0, -0.0025); // spans z = [-0.020, +0.015]
  const filterMat = new THREE.MeshStandardMaterial({
    map: createCorkTexture(THREE),
    color: 0xffffff,
    roughness: 0.76,
    metalness: 0.0,
  });
  const filterMesh = new THREE.Mesh(filterGeo, filterMat);

  // Subtle gold filter collar ring at +15 mm
  const ringGeo = new THREE.CylinderGeometry(R * 1.012, R * 1.012, 0.0014, 22);
  ringGeo.rotateX(Math.PI / 2);
  ringGeo.translate(0, 0, 0.0152);
  const ringMat = new THREE.MeshStandardMaterial({
    color: 0xc29e58,
    roughness: 0.4,
    metalness: 0.35,
  });
  const ringMesh = new THREE.Mesh(ringGeo, ringMat);

  // 2. White ribbed paper (+15 mm -> +58 mm)
  const paperGeo = new THREE.CylinderGeometry(R * 0.99, R, 0.043, 22);
  paperGeo.rotateX(Math.PI / 2);
  paperGeo.translate(0, 0, 0.0365);
  const paperMat = new THREE.MeshStandardMaterial({
    map: createPaperTexture(THREE),
    color: 0xffffff,
    roughness: 0.85,
    metalness: 0.0,
  });
  const paperMesh = new THREE.Mesh(paperGeo, paperMat);

  // 3. Glowing ember ring (+58 mm -> +60.6 mm)
  const emberGeo = new THREE.CylinderGeometry(R * 0.94, R * 0.99, 0.0028, 22);
  emberGeo.rotateX(Math.PI / 2);
  emberGeo.translate(0, 0, 0.0593);
  const emberMat = new THREE.MeshStandardMaterial({
    color: 0x331c14,
    emissive: new THREE.Color(0xff420a),
    emissiveIntensity: 1.9,
    roughness: 0.9,
  });
  const emberMesh = new THREE.Mesh(emberGeo, emberMat);

  // 4. Flaky light-grey ash tip (+60.6 mm -> +67.2 mm)
  const ashGeo = new THREE.CylinderGeometry(R * 0.68, R * 0.93, 0.0068, 18);
  ashGeo.rotateX(Math.PI / 2);
  ashGeo.translate(0, 0, 0.064);
  const ashMat = new THREE.MeshStandardMaterial({
    map: createAshTexture(THREE),
    color: 0xd0ccc6,
    emissive: new THREE.Color(0x992004),
    emissiveIntensity: 0.25,
    roughness: 0.98,
  });
  const ashMesh = new THREE.Mesh(ashGeo, ashMat);

  const emberLight = new THREE.PointLight(0xff5a1f, 0.07, 0.14);
  emberLight.position.set(0, 0, 0.065);

  const tipMarker = new THREE.Object3D();
  tipMarker.position.set(0, 0, 0.066);

  stick.add(filterMesh, ringMesh, paperMesh, emberMesh, ashMesh, emberLight, tipMarker);

  // 5. World-space rising 3D smoke wisps (28 pooled sprites)
  const smokeGroup = new THREE.Group();
  rootGroup.add(smokeGroup);

  const NUM_PUFFS = 28;
  const smokeTex = typeof document !== 'undefined' ? createSoftSmokeTexture(THREE) : null;
  const puffs = [];
  for (let i = 0; i < NUM_PUFFS; i++) {
    const mat = new THREE.SpriteMaterial({
      map: smokeTex,
      color: 0xd8dde6,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.visible = false;
    sprite.frustumCulled = false;
    smokeGroup.add(sprite);
    puffs.push({
      sprite,
      mat,
      active: false,
      age: 0,
      life: 1.8,
      vx: 0,
      vy: 0.055,
      vz: 0,
      phase: Math.random() * Math.PI * 2,
      baseScale: 0.008,
    });
  }

  let nextPuffIdx = 0;
  let spawnAccum = 0;
  let lastTime = 0;
  let mouthCache = null;

  // Scratch math objects (zero GC per frame)
  const headMat4 = new THREE.Matrix4();
  const headQuat = new THREE.Quaternion();
  const localQuat = new THREE.Quaternion();
  const localEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const tipWorldPos = new THREE.Vector3();
  const axisRight = new THREE.Vector3();
  const axisUp = new THREE.Vector3();
  const axisFwd = new THREE.Vector3();

  function spawnPuff(origin, drawBoost) {
    const p = puffs[nextPuffIdx];
    nextPuffIdx = (nextPuffIdx + 1) % NUM_PUFFS;
    p.active = true;
    p.age = 0;
    p.life = 1.65 + Math.random() * 0.75;
    p.vx = (Math.random() - 0.5) * 0.012;
    p.vy = 0.052 + Math.random() * 0.022 + drawBoost * 0.018;
    p.vz = (Math.random() - 0.5) * 0.01;
    p.phase = Math.random() * Math.PI * 2;
    p.baseScale = 0.007 + drawBoost * 0.004;
    p.sprite.position.copy(origin);
    p.sprite.scale.setScalar(p.baseScale);
    p.sprite.visible = true;
  }

  /**
   * Positions the cigarette inside the lip parting seam, deforms the upper and lower
   * GNM-v4 lip vertices smoothly around the cylinder (MUST be called BEFORE solver.computeNormals()),
   * and animates ember + smoke wisps.
   */
  function updateAndWrapLips(solver, nowMs, opts = {}) {
    const {
      visible = true,
      side = 'left',
      smokeEnabled = true,
      jawDrop = 0,
      pucker = 0,
      wireframe = false,
    } = opts;

    const dt = lastTime > 0 ? Math.min(0.05, (nowMs - lastTime) / 1000) : 0.016;
    lastTime = nowMs;

    cigGroup.visible = visible;
    filterMat.wireframe = wireframe;
    paperMat.wireframe = wireframe;
    emberMat.wireframe = wireframe;
    ashMat.wireframe = wireframe;

    if (visible && solver) {
      if (!mouthCache) mouthCache = buildMouthWrapCache(solver);

      const anchor = MOUTH_ANCHORS[side] || MOUTH_ANCHORS.left;
      const pv = solver.posedVerts;
      const u3 = anchor.upperVert * 3;
      const l3 = anchor.lowerVert * 3;

      // Head rotation quaternion from GNM-v4 head joint (joint 1)
      const RMat = solver.worldR;
      headMat4.set(
        RMat[9],  RMat[10], RMat[11], 0,
        RMat[12], RMat[13], RMat[14], 0,
        RMat[15], RMat[16], RMat[17], 0,
        0,        0,        0,        1
      );
      headQuat.setFromRotationMatrix(headMat4);

      // Cigarette orientation in world space (natural corner angle + slight jaw-drop droop)
      const pitchRad = ((anchor.pitchDeg + jawDrop * 14) * Math.PI) / 180;
      const yawRad = (anchor.yawDeg * Math.PI) / 180;
      localEuler.set(pitchRad, yawRad, 0, 'YXZ');
      localQuat.setFromEuler(localEuler);
      cigGroup.quaternion.copy(headQuat).multiply(localQuat);

      // Extract orthonormal cigarette axes in world space:
      // axisRight = sideways across mouth, axisUp = up from lip seam, axisFwd = outward along cigarette
      axisRight.set(1, 0, 0).applyQuaternion(cigGroup.quaternion);
      axisUp.set(0, 1, 0).applyQuaternion(cigGroup.quaternion);
      axisFwd.set(0, 0, 1).applyQuaternion(cigGroup.quaternion);

      // Compute anchor right INSIDE the true lip parting seam!
      // When mouth is closed, sits centered between upper & lower seam;
      // when jaw drops, rides down with lower lip so upper lip parts cleanly away above it.
      const lowerWeight = Math.min(0.88, 0.5 + jawDrop * 0.65);
      const upperWeight = 1.0 - lowerWeight;
      // Seat 1.5mm inward along -axisFwd so the lip edge wraps cleanly around the cork filter
      const inset = 0.0015;
      const ax = pv[u3] * upperWeight + pv[l3] * lowerWeight - axisFwd.x * inset;
      const ay = pv[u3 + 1] * upperWeight + pv[l3 + 1] * lowerWeight - axisFwd.y * inset;
      const az = pv[u3 + 2] * upperWeight + pv[l3 + 2] * lowerWeight - axisFwd.z * inset;
      cigGroup.position.set(ax, ay, az);

      // --- Real-Time 3D Lip-Wrap Soft Deformation on GNM-v4 posedVerts ---
      // Smoothly parts upper lip vertices UP over the top of the cylinder and
      // lower lip vertices DOWN under the bottom of the cylinder, with organic flesh falloff.
      const rWrap = R + 0.00055; // 4.05 mm clearance radius (snug zero-clip lip grip)
      const sideReach = 0.015;   // 15 mm lateral smooth blending along lips
      const rx = axisRight.x, ry = axisRight.y, rz = axisRight.z;
      const ux = axisUp.x,    uy = axisUp.y,    uz = axisUp.z;
      const fx = axisFwd.x,   fy = axisFwd.y,   fz = axisFwd.z;

      const mIdx = mouthCache.indices;
      const mLo = mouthCache.isLower;
      const mW = mouthCache.weights;
      const mCount = mouthCache.count;

      for (let i = 0; i < mCount; i++) {
        const v3 = mIdx[i] * 3;
        const dx = pv[v3] - ax;
        const dy = pv[v3 + 1] - ay;
        const dz = pv[v3 + 2] - az;

        // Project into cigarette's local frame (u=side, v=up, w=along)
        const w = dx * fx + dy * fy + dz * fz;
        if (w < -0.018 || w > 0.016) continue;

        const u = dx * rx + dy * ry + dz * rz;
        const absU = Math.abs(u);
        if (absU > sideReach) continue;

        const v = dx * ux + dy * uy + dz * uz;

        // Smooth cylindrical arch directly over/under cigarette + organic Gaussian cheek/lip shoulder
        let archH;
        if (absU < rWrap * 0.85) {
          archH = Math.sqrt(Math.max(0, rWrap * rWrap - u * u));
        } else {
          const edgeVal = Math.sqrt(rWrap * rWrap - (rWrap * 0.85) * (rWrap * 0.85));
          const tSide = (absU - rWrap * 0.85) / (sideReach - rWrap * 0.85);
          archH = edgeVal * Math.exp(-tSide * tSide * 3.8);
        }

        // Smooth axial falloff deep inside mouth (-18mm) and out in front (+16mm)
        const wFade = w < 0
          ? Math.max(0, 1.0 + w / 0.018)
          : Math.max(0, 1.0 - w / 0.016);
        const targetH = archH * Math.min(1, wFade * 1.8) * mW[i];
        if (targetH <= 1e-5) continue;

        if (mLo[i] === 0) {
          // Upper lip & upper mouth skin: push smoothly UP over the top of the cigarette
          // Also apply gentle falloff for skin higher up toward nose so it stays plush, not stretched
          if (v < targetH && v > -0.008) {
            const push = (targetH - v);
            pv[v3]     += ux * push + fx * push * 0.14;
            pv[v3 + 1] += uy * push + fy * push * 0.14;
            pv[v3 + 2] += uz * push + fz * push * 0.14;
          }
        } else {
          // Lower lip & lower mouth skin: cradle smoothly DOWN beneath the cigarette
          const targetLo = -targetH;
          if (v > targetLo && v < 0.008) {
            const push = (v - targetLo);
            pv[v3]     -= ux * push - fx * push * 0.14;
            pv[v3 + 1] -= uy * push - fy * push * 0.14;
            pv[v3 + 2] -= uz * push - fz * push * 0.14;
          }
        }
      }

      // Animated ember glow (pulses warmer when puckering/inhaling)
      const drawBoost = Math.max(0, Math.min(1, pucker * 1.4));
      const flicker = 0.25 * Math.sin(nowMs * 0.007) + 0.12 * Math.sin(nowMs * 0.019);
      emberMat.emissiveIntensity = 1.7 + flicker + drawBoost * 2.5;
      ashMat.emissiveIntensity = 0.22 + drawBoost * 0.55;
      emberLight.intensity = 0.055 + drawBoost * 0.13;

      cigGroup.updateMatrixWorld(true);
      tipMarker.getWorldPosition(tipWorldPos);

      if (smokeEnabled) {
        const spawnInterval = drawBoost > 0.25 ? 0.055 : 0.095;
        spawnAccum += dt;
        while (spawnAccum >= spawnInterval) {
          spawnAccum -= spawnInterval;
          spawnPuff(tipWorldPos, drawBoost);
        }
      }
    }

    // Step world-space rising smoke wisps
    smokeGroup.visible = smokeEnabled;
    if (smokeEnabled) {
      for (let i = 0; i < NUM_PUFFS; i++) {
        const p = puffs[i];
        if (!p.active) continue;
        p.age += dt;
        if (p.age >= p.life) {
          p.active = false;
          p.sprite.visible = false;
          p.mat.opacity = 0;
          continue;
        }
        const t = p.age / p.life;
        const curlX = Math.sin(p.age * 2.8 + p.phase) * 0.018;
        const curlZ = Math.cos(p.age * 2.1 + p.phase) * 0.012;
        p.sprite.position.x += (p.vx + curlX) * dt;
        p.sprite.position.y += p.vy * (1.0 - t * 0.35) * dt;
        p.sprite.position.z += (p.vz + curlZ) * dt;

        const scale = p.baseScale + t * 0.042;
        p.sprite.scale.setScalar(scale);

        const fadeIn = Math.min(1, t * 7.0);
        const fadeOut = Math.pow(1 - t, 1.45);
        p.mat.opacity = 0.32 * fadeIn * fadeOut;
      }
    }
  }

  return {
    group: rootGroup,
    updateAndWrapLips,
  };
}
