/**
 * Procedurally sculpted 3D Fedora hat that auto-tailors to GNM-v4's cranium
 * dimensions and follows the head kinematic joint (neck + head) rigidly.
 */

export const FEDORA_STYLES = [
  {
    id: 'noir',
    name: 'Noir Charcoal',
    felt: '#232428',
    ribbon: '#121316',
    feather: '#c87f47',
    swatch: '#2a2c32',
  },
  {
    id: 'saddle',
    name: 'Saddle Tan',
    felt: '#7b5539',
    ribbon: '#2c1e16',
    feather: '#d6a45b',
    swatch: '#8b6242',
  },
  {
    id: 'espresso',
    name: 'Espresso Felt',
    felt: '#3f2e25',
    ribbon: '#1c1512',
    feather: '#b8503c',
    swatch: '#4c382e',
  },
  {
    id: 'ivory',
    name: 'Ivory Panama',
    felt: '#dfd5c3',
    ribbon: '#1e1d1b',
    feather: '#8a3a2f',
    swatch: '#dfd5c3',
  },
  {
    id: 'burgundy',
    name: 'Burgundy Felt',
    felt: '#58222a',
    ribbon: '#1d1215',
    feather: '#d4a35a',
    swatch: '#6b2933',
  },
];

/**
 * Builds the pinched center-dent fedora crown in unit-normalized ellipse space
 * (hatband radius = 1.0 in X and Z, height = 0..1.18 in normalized units where 1 unit ~ 0.1m).
 */
function buildCrownGeometry(THREE) {
  const segU = 68;  // around circumference
  const segV = 26;  // base -> top center
  const H = 1.18;

  const positions = [];
  const indices = [];

  for (let iv = 0; iv <= segV; iv++) {
    const t = iv / segV; // 0 = hatband base, ~0.72 = crown rim, 1.0 = center of top dent
    for (let iu = 0; iu <= segU; iu++) {
      const theta = (iu / segU) * Math.PI * 2;
      const sx = Math.sin(theta); // +X = left, -X = right
      const cz = Math.cos(theta); // +Z = front, -Z = back

      let r, y;
      if (t <= 0.74) {
        // Side wall rising from hatband to top ridge
        const s = t / 0.74;
        const taper = 1.0 - 0.13 * Math.pow(s, 1.35);

        // Classic front-side finger pinches around theta ≈ ±38 deg (cz > 0.3, |sx| ~ 0.6)
        const frontMask = Math.max(0, cz);
        const sideMask = Math.exp(-Math.pow((Math.abs(sx) - 0.58) / 0.28, 2));
        const vertPinch = Math.sin(Math.pow(s, 0.85) * Math.PI * 0.92);
        const pinch = 0.16 * frontMask * sideMask * vertPinch;

        r = taper - pinch;
        // Slight classic rake: front of crown slightly higher than back
        const ridgeHeight = H * (1.0 + 0.045 * cz - 0.03 * cz * cz);
        y = s * ridgeHeight;
      } else {
        // Top cap curving smoothly down into a front-to-back center crease (dent)
        const u = (t - 0.74) / 0.26; // 0 = outer crown ridge, 1 = center line
        const ridgeR = 0.87 - 0.16 * Math.max(0, cz) * Math.exp(-Math.pow((Math.abs(sx) - 0.58) / 0.28, 2)) * Math.sin(0.92 * Math.PI);
        r = ridgeR * (1.0 - u);

        const ridgeHeight = H * (1.0 + 0.045 * cz - 0.03 * cz * cz);
        // Smooth raised rim shoulder then dipping into a front-to-back center valley
        const xNorm = r * sx;
        const centerValley = Math.exp(-Math.pow(xNorm / 0.34, 2));
        // Deeper crease in the middle, softer toward front & back tips
        const zProfile = 0.55 + 0.45 * (1.0 - cz * cz * 0.75);
        const dentDepth = 0.24 * centerValley * zProfile * Math.sin(u * Math.PI * 0.5);
        const shoulderLift = 0.035 * Math.sin(u * Math.PI);
        y = ridgeHeight + shoulderLift - dentDepth;
      }

      positions.push(r * sx, y, r * cz);
    }
  }

  const row = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * row + iu;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds the classic snap-brim fedora brim (front dips down, back sweeps up)
 * with realistic felt thickness along the outer rolled edge.
 */
function buildBrimGeometry(THREE) {
  const segU = 68;
  const segR = 10;
  const thickness = 0.036;

  // Inner start (slightly inside crown base for watertight join) to outer brim edge
  const rInner = 0.94;
  const brimWidthSide = 0.66;
  const brimWidthFront = 0.72;
  const brimWidthBack = 0.56;

  function brimPoint(theta, f, isBottom) {
    const sx = Math.sin(theta);
    const cz = Math.cos(theta);
    const width =
      brimWidthSide * (1 - cz * cz) +
      (cz >= 0 ? brimWidthFront : brimWidthBack) * (cz * cz);

    const r = rInner + f * width;
    // Classic snap brim profile: dips gently in front (+Z), curls smoothly up in back (-Z) & sides
    const frontSnap = -0.22 * Math.pow(Math.max(0, cz), 1.35) * Math.pow(f, 1.35);
    const backCurl = 0.26 * Math.pow(Math.max(0, -cz), 1.2) * Math.pow(f, 1.45);
    const sideLift = 0.06 * (sx * sx) * Math.pow(f, 1.5);
    const baseSlope = -0.04 * f;
    let y = baseSlope + frontSnap + backCurl + sideLift;

    if (isBottom) {
      // Taper slightly at outer rim edge
      const thickHere = thickness * (1.0 - 0.35 * Math.pow(f, 2));
      y -= thickHere;
    }
    return [r * sx, y, r * cz];
  }

  const positions = [];
  const indices = [];
  const row = segU + 1;

  // Top surface
  for (let ir = 0; ir <= segR; ir++) {
    const f = ir / segR;
    for (let iu = 0; iu <= segU; iu++) {
      const theta = (iu / segU) * Math.PI * 2;
      const p = brimPoint(theta, f, false);
      positions.push(p[0], p[1], p[2]);
    }
  }
  const bottomOffset = (segR + 1) * row;

  // Bottom surface
  for (let ir = 0; ir <= segR; ir++) {
    const f = ir / segR;
    for (let iu = 0; iu <= segU; iu++) {
      const theta = (iu / segU) * Math.PI * 2;
      const p = brimPoint(theta, f, true);
      positions.push(p[0], p[1], p[2]);
    }
  }

  // Top triangles (normals pointing +Y)
  for (let ir = 0; ir < segR; ir++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = ir * row + iu;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, d);
      indices.push(a, d, b);
    }
  }

  // Bottom triangles (normals pointing -Y)
  for (let ir = 0; ir < segR; ir++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = bottomOffset + ir * row + iu;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, d, c);
      indices.push(a, b, d);
    }
  }

  // Stitch outer rim edge cleanly
  const topEdge = segR * row;
  const botEdge = bottomOffset + segR * row;
  for (let iu = 0; iu < segU; iu++) {
    const t0 = topEdge + iu;
    const t1 = t0 + 1;
    const b0 = botEdge + iu;
    const b1 = b0 + 1;
    indices.push(t0, b0, b1);
    indices.push(t0, b1, t1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds the snug grosgrain ribbon hatband wrapping the base of the crown.
 */
function buildRibbonGeometry(THREE) {
  const segU = 68;
  const segV = 5;
  const bandH = 0.25;
  const positions = [];
  const indices = [];

  for (let iv = 0; iv <= segV; iv++) {
    const s = iv / segV;
    const y = 0.005 + s * bandH;
    const sCrown = (y / 1.18) / 0.74;
    const rBase = (1.0 - 0.13 * Math.pow(Math.max(0, sCrown), 1.35)) + 0.018;
    for (let iu = 0; iu <= segU; iu++) {
      const theta = (iu / segU) * Math.PI * 2;
      positions.push(rBase * Math.sin(theta), y, rBase * Math.cos(theta));
    }
  }

  const row = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * row + iu;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

export function createFedoraRig(THREE) {
  // Outer anchor driven directly by GNM-v4 head joint worldR & worldT
  const headAnchor = new THREE.Group();
  headAnchor.matrixAutoUpdate = false;

  // Inner hat group positioned/scaled in head-joint local coordinates
  const hatLocal = new THREE.Group();
  headAnchor.add(hatLocal);

  const feltMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(FEDORA_STYLES[0].felt),
    roughness: 0.9,
    metalness: 0.0,
    sheen: 0.45,
    sheenRoughness: 0.85,
    sheenColor: new THREE.Color(0x888888),
  });

  const ribbonMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(FEDORA_STYLES[0].ribbon),
    roughness: 0.42,
    metalness: 0.05,
    sheen: 0.65,
    sheenRoughness: 0.35,
    sheenColor: new THREE.Color(0x555555),
  });

  const featherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(FEDORA_STYLES[0].feather),
    roughness: 0.55,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  const crownMesh = new THREE.Mesh(buildCrownGeometry(THREE), feltMat);
  const brimMesh = new THREE.Mesh(buildBrimGeometry(THREE), feltMat);
  const ribbonMesh = new THREE.Mesh(buildRibbonGeometry(THREE), ribbonMat);
  crownMesh.frustumCulled = false;
  brimMesh.frustumCulled = false;
  ribbonMesh.frustumCulled = false;

  // Subtle folded grosgrain bow & tucked accent feather on subject's left side (+X)
  const bowGroup = new THREE.Group();
  bowGroup.position.set(1.015, 0.13, 0.14);
  bowGroup.rotation.y = Math.PI * 0.45;

  const keeper = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.25, 0.045), ribbonMat);
  const wingL = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.21, 0.025), ribbonMat);
  wingL.position.set(-0.14, 0, -0.005);
  wingL.rotation.z = 0.06;
  const wingR = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.21, 0.025), ribbonMat);
  wingR.position.set(0.14, 0, -0.005);
  wingR.rotation.z = -0.06;
  bowGroup.add(keeper, wingL, wingR);

  // Sleek subtle accent feather tucked behind the bow
  const featherShape = new THREE.Shape();
  featherShape.moveTo(0, 0);
  featherShape.quadraticCurveTo(0.08, 0.28, 0.02, 0.56);
  featherShape.quadraticCurveTo(-0.07, 0.32, 0, 0);
  const featherGeo = new THREE.ShapeGeometry(featherShape, 12);
  const featherMesh = new THREE.Mesh(featherGeo, featherMat);
  featherMesh.position.set(-0.04, 0.11, -0.015);
  featherMesh.rotation.z = 0.38;
  featherMesh.rotation.y = -0.18;
  bowGroup.add(featherMesh);

  hatLocal.add(crownMesh, brimMesh, ribbonMesh, bowGroup);

  const jointMat = new THREE.Matrix4();

  function setStyle(styleId) {
    const s = FEDORA_STYLES.find((x) => x.id === styleId) || FEDORA_STYLES[0];
    feltMat.color.set(s.felt);
    ribbonMat.color.set(s.ribbon);
    featherMat.color.set(s.feather);
  }

  function updateFitAndPose(solver, opts = {}) {
    const {
      visible = true,
      scaleMul = 1.0,
      tiltPitchDeg = -6,  // slight forward tilt over the brow
      tiltRollDeg = 4,    // classic subtle jaunty tilt
      wireframe = false,
    } = opts;

    headAnchor.visible = visible;
    if (!visible || !solver) return;

    feltMat.wireframe = wireframe;
    ribbonMat.wireframe = wireframe;

    // 1. Apply exact GNM-v4 head joint transform (joint index 1 = 'head', which already includes neck FK!)
    const R = solver.worldR;
    const T = solver.worldT;
    // worldR[9..17] is row-major 3x3; Three.js Matrix4.set takes row-major arguments!
    jointMat.set(
      R[9],  R[10], R[11], T[3],
      R[12], R[13], R[14], T[4],
      R[15], R[16], R[17], T[5],
      0,     0,     0,     1
    );
    headAnchor.matrix.copy(jointMat);
    headAnchor.matrixWorldNeedsUpdate = true;

    // 2. Auto-tailor hat size & seating to current morphed/scanned cranium
    const fit = solver.getCraniumFit();
    const sx = fit.rx * 1.045 * scaleMul;
    const sz = fit.rz * 1.035 * scaleMul;
    // Ensure crown height comfortably clears the top of the skull even under the center dent
    const sy = Math.max(fit.rx * 1.18, fit.crownClearance * 1.65) * scaleMul;

    hatLocal.position.set(
      fit.localX,
      fit.localY - 0.004,
      fit.localZ - 0.004
    );
    hatLocal.scale.set(sx, sy, sz);
    hatLocal.rotation.set(
      (tiltPitchDeg * Math.PI) / 180,
      0,
      (tiltRollDeg * Math.PI) / 180,
      'YXZ'
    );
  }

  return {
    group: headAnchor,
    setStyle,
    updateFitAndPose,
  };
}
