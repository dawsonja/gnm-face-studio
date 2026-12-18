/**
 * Procedurally sculpted 3D Cigarette prop with animated pulsing ember
 * and world-space rising 3D smoke wisps, anchored directly to live deformed
 * GNM-v4 lip vertices (tracks talking, smiling, jaw drop, and head pose).
 */

// Exact GNM-v4 lip seam vertex pairs (upper lip, lower lip)
export const MOUTH_ANCHORS = {
  left: {
    label: 'Left Corner',
    upperVert: 4685,
    lowerVert: 4595,
    yawDeg: 18,
    pitchDeg: 9,   // slight downward droop (+X rotation tilts +Z down)
  },
  center: {
    label: 'Center',
    upperVert: 12271,
    lowerVert: 12284,
    yawDeg: 0,
    pitchDeg: 7,
  },
  right: {
    label: 'Right Corner',
    upperVert: 10813,
    lowerVert: 10723,
    yawDeg: -18,
    pitchDeg: 9,
  },
};

function createSoftSmokeTexture(THREE) {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(225, 228, 235, 0.55)');
  grad.addColorStop(0.45, 'rgba(205, 210, 220, 0.24)');
  grad.addColorStop(1.0, 'rgba(190, 195, 205, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

export function createCigaretteRig(THREE) {
  // Root group containing both the lip-anchored cigarette AND world-space smoke particles
  const rootGroup = new THREE.Group();

  // Cigarette body group (positioned on live lip vertex, oriented by head worldR + natural droop)
  const cigGroup = new THREE.Group();
  rootGroup.add(cigGroup);

  // Inner mesh oriented along +Z (0 = lip contact point, -0.007m inside lips, +0.068m lit tip)
  const stick = new THREE.Group();
  cigGroup.add(stick);

  const R = 0.0039; // 7.8 mm realistic diameter

  // 1. Cork filter (-0.007m -> +0.015m)
  const filterGeo = new THREE.CylinderGeometry(R, R * 0.98, 0.022, 20);
  filterGeo.rotateX(Math.PI / 2);
  filterGeo.translate(0, 0, 0.004);
  const filterMat = new THREE.MeshStandardMaterial({
    color: 0xd08a46,
    roughness: 0.78,
    metalness: 0.0,
  });
  const filterMesh = new THREE.Mesh(filterGeo, filterMat);

  // Subtle gold filter collar ring
  const ringGeo = new THREE.CylinderGeometry(R * 1.015, R * 1.015, 0.0016, 20);
  ringGeo.rotateX(Math.PI / 2);
  ringGeo.translate(0, 0, 0.0152);
  const ringMat = new THREE.MeshStandardMaterial({
    color: 0xb89652,
    roughness: 0.45,
    metalness: 0.35,
  });
  const ringMesh = new THREE.Mesh(ringGeo, ringMat);

  // 2. White cigarette paper (+0.015m -> +0.058m)
  const paperGeo = new THREE.CylinderGeometry(R * 0.99, R, 0.043, 20);
  paperGeo.rotateX(Math.PI / 2);
  paperGeo.translate(0, 0, 0.0365);
  const paperMat = new THREE.MeshStandardMaterial({
    color: 0xebe7de,
    roughness: 0.86,
    metalness: 0.0,
  });
  const paperMesh = new THREE.Mesh(paperGeo, paperMat);

  // 3. Glowing ember band (+0.058m -> +0.0615m)
  const emberGeo = new THREE.CylinderGeometry(R * 0.95, R * 0.99, 0.0038, 20);
  emberGeo.rotateX(Math.PI / 2);
  emberGeo.translate(0, 0, 0.0596);
  const emberMat = new THREE.MeshStandardMaterial({
    color: 0x2c1c18,
    emissive: new THREE.Color(0xff3e0a),
    emissiveIntensity: 1.8,
    roughness: 0.9,
  });
  const emberMesh = new THREE.Mesh(emberGeo, emberMat);

  // 4. Tapered charred ash tip (+0.0615m -> +0.0685m)
  const ashGeo = new THREE.CylinderGeometry(R * 0.62, R * 0.94, 0.0072, 16);
  ashGeo.rotateX(Math.PI / 2);
  ashGeo.translate(0, 0, 0.065);
  const ashMat = new THREE.MeshStandardMaterial({
    color: 0x4b4947,
    emissive: new THREE.Color(0x881d05),
    emissiveIntensity: 0.35,
    roughness: 0.98,
  });
  const ashMesh = new THREE.Mesh(ashGeo, ashMat);

  // Subtle warm ember glow light right at the tip
  const emberLight = new THREE.PointLight(0xff5a1f, 0.08, 0.14);
  emberLight.position.set(0, 0, 0.067);

  // Invisible tip marker to read exact world-space smoke spawn point
  const tipMarker = new THREE.Object3D();
  tipMarker.position.set(0, 0, 0.067);

  stick.add(filterMesh, ringMesh, paperMesh, emberMesh, ashMesh, emberLight, tipMarker);

  // 5. World-space animated rising smoke wisps (28 pooled sprites — zero per-frame allocations)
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

  // Scratch math objects (zero GC)
  const headMat4 = new THREE.Matrix4();
  const headQuat = new THREE.Quaternion();
  const localQuat = new THREE.Quaternion();
  const localEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const tipWorldPos = new THREE.Vector3();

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

  function update(solver, nowMs, opts = {}) {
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
      const anchor = MOUTH_ANCHORS[side] || MOUTH_ANCHORS.left;
      const pv = solver.posedVerts;
      const u3 = anchor.upperVert * 3;
      const l3 = anchor.lowerVert * 3;

      // Rest primarily on the lower lip so jaw movement carries the cigarette naturally
      const ax = pv[u3] * 0.30 + pv[l3] * 0.70;
      const ay = pv[u3 + 1] * 0.30 + pv[l3 + 1] * 0.70;
      const az = pv[u3 + 2] * 0.30 + pv[l3 + 2] * 0.70;
      cigGroup.position.set(ax, ay, az);

      // Head rotation quaternion from GNM-v4 head joint (joint 1)
      const R = solver.worldR;
      headMat4.set(
        R[9],  R[10], R[11], 0,
        R[12], R[13], R[14], 0,
        R[15], R[16], R[17], 0,
        0,     0,     0,     1
      );
      headQuat.setFromRotationMatrix(headMat4);

      // Natural lip corner angle + gentle downward droop when jaw opens
      const pitchRad = ((anchor.pitchDeg + jawDrop * 16) * Math.PI) / 180;
      const yawRad = (anchor.yawDeg * Math.PI) / 180;
      localEuler.set(pitchRad, yawRad, 0, 'YXZ');
      localQuat.setFromEuler(localEuler);
      cigGroup.quaternion.copy(headQuat).multiply(localQuat);

      // Subtle animated ember glow (pulses warmer when puckering/drawing)
      const drawBoost = Math.max(0, Math.min(1, pucker * 1.4));
      const flicker = 0.25 * Math.sin(nowMs * 0.007) + 0.12 * Math.sin(nowMs * 0.019);
      emberMat.emissiveIntensity = 1.65 + flicker + drawBoost * 2.4;
      ashMat.emissiveIntensity = 0.28 + drawBoost * 0.65;
      emberLight.intensity = 0.06 + drawBoost * 0.14;

      // Update world matrices to read exact 3D tip location for smoke spawning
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

    // Step all active smoke puffs in world space (even briefly fading out after toggle off)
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
        // Gentle buoyant upward drift with slow atmospheric curl
        const curlX = Math.sin(p.age * 2.8 + p.phase) * 0.018;
        const curlZ = Math.cos(p.age * 2.1 + p.phase) * 0.012;
        p.sprite.position.x += (p.vx + curlX) * dt;
        p.sprite.position.y += p.vy * (1.0 - t * 0.35) * dt;
        p.sprite.position.z += (p.vz + curlZ) * dt;

        const scale = p.baseScale + t * 0.042;
        p.sprite.scale.setScalar(scale);

        // Smooth fade-in then long wispy fade-out
        const fadeIn = Math.min(1, t * 7.0);
        const fadeOut = Math.pow(1 - t, 1.45);
        p.mat.opacity = 0.34 * fadeIn * fadeOut;
      }
    }
  }

  return {
    group: rootGroup,
    update,
  };
}
