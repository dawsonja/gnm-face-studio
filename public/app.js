import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadGNMModel, eulerYXZToAxisAngle } from '/gnm-solver.js?v=6';
import {
  MEDIAPIPE_TO_IBUG68,
  extractIbug68FromMediaPipe,
  mapBlendshapesToGNM,
  extractHeadPoseFromLandmarks,
  sampleSkinToneFromVideo,
  detectTongueFromVideo,
} from '/mediapipe-bridge.js?v=6';
import { createFedoraRig, FEDORA_STYLES } from '/fedora.js?v=6';
import { createCigaretteRig } from '/cigarette.js?v=6';

// ---------------------------------------------------------------------------
// Studio Palettes & Sculptor Controls
// ---------------------------------------------------------------------------
const SKIN_PALETTE = [
  { name: 'Porcelain', hex: '#ecd2be' },
  { name: 'Warm Sand', hex: '#dfb494' },
  { name: 'Golden Olive', hex: '#c89671' },
  { name: 'Bronze', hex: '#9e6d4b' },
  { name: 'Chestnut', hex: '#764d36' },
  { name: 'Deep Espresso', hex: '#4f3224' },
];

const IRIS_PALETTE = [
  { name: 'Espresso', hex: '#3d2518' },
  { name: 'Warm Hazel', hex: '#785a32' },
  { name: 'Amber', hex: '#a66e2c' },
  { name: 'Emerald', hex: '#3d7055' },
  { name: 'Ocean Blue', hex: '#3b6a94' },
  { name: 'Silver Grey', hex: '#75828c' },
];

const SCULPT_DEFS = [
  { label: 'Head Width & Scale', mode: 0 },
  { label: 'Face Length', mode: 1 },
  { label: 'Jaw & Chin Structure', mode: 2 },
  { label: 'Cheekbone Prominence', mode: 3 },
  { label: 'Brow & Forehead', mode: 4 },
  { label: 'Nose Bridge & Tip', mode: 5 },
  { label: 'Eyeball Proportion', mode: 48 },
  { label: 'Dental Arch', mode: 51 },
];

const EXPRESSION_PRESETS = {
  neutral: {},
  smile: {
    lip_corner_puller_l: 0.85,
    lip_corner_puller_r: 0.85,
    cheek_raiser_l: 0.55,
    cheek_raiser_r: 0.55,
    lid_tightener_l: 0.3,
    lid_tightener_r: 0.3,
    jaw_drop: 0.14,
  },
  surprise: {
    inner_brow_raiser_l: 0.85,
    inner_brow_raiser_r: 0.85,
    outer_brow_raiser_l: 0.75,
    outer_brow_raiser_r: 0.75,
    upper_lid_raiser_l: 0.8,
    upper_lid_raiser_r: 0.8,
    jaw_drop: 0.62,
    lip_funneler_lb: 0.35,
    lip_funneler_lt: 0.35,
    lip_funneler_rb: 0.35,
    lip_funneler_rt: 0.35,
  },
  wink: {
    eyes_closed_l: 1.0,
    cheek_raiser_l: 0.65,
    lip_corner_puller_l: 0.75,
    lip_corner_puller_r: 0.35,
    outer_brow_raiser_r: 0.45,
  },
  tongue: {
    jaw_drop: 0.58,
    lip_corner_puller_l: 0.3,
    lip_corner_puller_r: 0.3,
    tongue_out: 0.95,
    tongue_down: 0.3,
  },
  pucker: {
    lip_pucker_l: 0.95,
    lip_pucker_r: 0.95,
    cheek_suck_l: 0.45,
    cheek_suck_r: 0.45,
    chin_raiser_b: 0.3,
  },
};

// ---------------------------------------------------------------------------
// Global Studio State
// ---------------------------------------------------------------------------
let solver = null;
let scene, camera, renderer, controls;
let keyLight, fillLight, rimLight, hemiLight;
let sharedGeo, skinMesh, innerMesh, corneaMesh;
let skinMat, innerMat, corneaMat;
let colorAttr;
let fedoraRig = null;
let cigaretteRig = null;

let baseIdentity = null;        // Neutral OR user's scanned face
let targetNewIdentity = null;   // Generated / remixed target face
let sculptOffsets = null;       // Manual sculptor offsets
let displayIdentity = null;     // Smoothed identity rendered each frame
let hasScannedFace = false;
let morphFactor = 1.0;          // 0 = baseIdentity, 1 = targetNewIdentity

const savedSlots = [null, null, null, null];
let activeSlotIndex = -1;

// Expressions & pose state
let targetExpression = null;
let smoothedExpression = null;
let presetExpression = null;
let tongueManual = { out: 0, lr: 0, ud: 0 };

let targetPose = { pitch: 0, yaw: 0, roll: 0, gazePitch: 0, gazeYaw: 0, tx: 0, ty: 0 };
let smoothedPose = { pitch: 0, yaw: 0, roll: 0, gazePitch: 0, gazeYaw: 0, tx: 0, ty: 0 };
let jointRotations = new Float32Array(12);
const headTranslation = new Float32Array(3);
const zeroTranslation = new Float32Array(3);

// Appearance state
let currentRenderMode = 'natural';
let currentSkinHex = SKIN_PALETTE[1].hex;
let currentIrisHex = IRIS_PALETTE[1].hex;
let sampledWebcamSkinHex = null;
let fedoraState = {
  visible: true,
  style: FEDORA_STYLES[0].id,
  pitchDeg: -6,
  rollDeg: 4,
  scaleMul: 1.0,
};
let cigState = {
  visible: true,
  side: 'left',
  smokeEnabled: true,
};

// Tracking toggles & MediaPipe state
let mirrorExpressions = true;
let mirrorPose = true;
let trackTongueWebcam = true;
let mirrorCamera = true;
let expressionIntensity = 1.05;
let tongueSensitivity = 1.05;
let smoothingAlpha = 0.45;
let showLandmarkOverlay = true;
let latestTongue = { out: 0, left: 0, right: 0, up: 0, down: 0, cx: 0, cy: 0, detected: false };

let mpModule = null;
let videoLandmarker = null;
let imageLandmarker = null;
let webcamStream = null;
let webcamActive = false;
let lastVideoTime = -1;
let latestLandmarks = null;
let fpsFrames = 0;
let fpsLastTime = performance.now();

// Multi-frame face scan capture state
let isScanning = false;
const SCAN_TARGET_FRAMES = 14;
let scanAccum = null;
let scanCount = 0;

// Idle blink timer
let nextBlinkTime = performance.now() + 2600;
let blinkStartTime = -1;

// ---------------------------------------------------------------------------
// DOM References
// ---------------------------------------------------------------------------
const el = {
  container: document.getElementById('canvas-container'),
  loadingOverlay: document.getElementById('loading-overlay'),
  loadingFill: document.getElementById('loading-bar-fill'),
  loadingSub: document.getElementById('loading-sub'),
  statusChip: document.getElementById('status-chip'),
  statusText: document.getElementById('status-text'),
  toast: document.getElementById('toast'),

  webcamPip: document.getElementById('webcam-pip'),
  webcamVideoWrap: document.getElementById('webcam-video-wrap'),
  webcamVideo: document.getElementById('webcam-video'),
  landmarkOverlay: document.getElementById('landmark-overlay'),
  webcamFps: document.getElementById('webcam-fps'),
  scanOverlay: document.getElementById('scan-overlay'),
  scanBarFill: document.getElementById('scan-bar-fill'),

  btnWebcam: document.getElementById('btn-webcam'),
  btnWebcamLabel: document.getElementById('btn-webcam-label'),
  btnScanFace: document.getElementById('btn-scan-face'),
  btnNewFace: document.getElementById('btn-new-face'),
  btnFedora: document.getElementById('btn-fedora'),
  btnCigarette: document.getElementById('btn-cigarette'),
  photoUploadInput: document.getElementById('photo-upload-input'),
  btnExportObj: document.getElementById('btn-export-obj'),
  btnToggleMeshOverlay: document.getElementById('btn-toggle-mesh-overlay'),
  btnHidePip: document.getElementById('btn-hide-pip'),

  sliderMorph: document.getElementById('slider-morph'),
  morphReadout: document.getElementById('morph-readout'),
  morphLeftLabel: document.getElementById('morph-left-label'),
  scanStatusNote: document.getElementById('scan-status-note'),

  btnGenNew: document.getElementById('btn-gen-new'),
  btnGenSibling: document.getElementById('btn-gen-sibling'),
  btnGenOpposite: document.getElementById('btn-gen-opposite'),
  btnGenReset: document.getElementById('btn-gen-reset'),
  btnSaveSlot: document.getElementById('btn-save-slot'),
  slotsRow: document.getElementById('slots-row'),
  sculptSliders: document.getElementById('sculpt-sliders'),
  btnZeroSculpt: document.getElementById('btn-zero-sculpt'),

  toggleExpressions: document.getElementById('toggle-expressions'),
  togglePose: document.getElementById('toggle-pose'),
  toggleTongueTrack: document.getElementById('toggle-tongue-track'),
  toggleMirror: document.getElementById('toggle-mirror'),
  sliderExprIntensity: document.getElementById('slider-expr-intensity'),
  valExprIntensity: document.getElementById('val-expr-intensity'),
  sliderTongueSens: document.getElementById('slider-tongue-sens'),
  valTongueSens: document.getElementById('val-tongue-sens'),
  sliderSmoothing: document.getElementById('slider-smoothing'),
  valSmoothing: document.getElementById('val-smoothing'),

  meterSmile: document.getElementById('meter-smile'),
  meterJaw: document.getElementById('meter-jaw'),
  meterBrow: document.getElementById('meter-brow'),
  meterTongue: document.getElementById('meter-tongue'),

  sliderTongueOut: document.getElementById('slider-tongue-out'),
  valTongueOut: document.getElementById('val-tongue-out'),
  sliderTongueLr: document.getElementById('slider-tongue-lr'),
  valTongueLr: document.getElementById('val-tongue-lr'),
  sliderTongueUd: document.getElementById('slider-tongue-ud'),
  valTongueUd: document.getElementById('val-tongue-ud'),
  btnResetTongue: document.getElementById('btn-reset-tongue'),

  toggleFedora: document.getElementById('toggle-fedora'),
  fedoraSwatches: document.getElementById('fedora-swatches'),
  valFedoraStyle: document.getElementById('val-fedora-style'),
  sliderFedoraPitch: document.getElementById('slider-fedora-pitch'),
  valFedoraPitch: document.getElementById('val-fedora-pitch'),
  sliderFedoraRoll: document.getElementById('slider-fedora-roll'),
  valFedoraRoll: document.getElementById('val-fedora-roll'),
  sliderFedoraScale: document.getElementById('slider-fedora-scale'),
  valFedoraScale: document.getElementById('val-fedora-scale'),

  toggleCigarette: document.getElementById('toggle-cigarette'),
  toggleCigSmoke: document.getElementById('toggle-cig-smoke'),

  skinSwatches: document.getElementById('skin-swatches'),
  irisSwatches: document.getElementById('iris-swatches'),
  btnMatchSkin: document.getElementById('btn-match-skin'),
  btnResetCamera: document.getElementById('btn-reset-camera'),
};

let toastTimer = null;
function showToast(msg, ms = 3200) {
  el.toast.textContent = msg;
  el.toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove('visible'), ms);
}

function setStatus(text, mode = '') {
  el.statusText.textContent = text;
  el.statusChip.classList.remove('live', 'scanning');
  if (mode) el.statusChip.classList.add(mode);
}

// ---------------------------------------------------------------------------
// Three.js Scene Initialization
// ---------------------------------------------------------------------------
function initThreeScene() {
  scene = new THREE.Scene();

  const w = el.container.clientWidth || window.innerWidth;
  const h = el.container.clientHeight || window.innerHeight;
  camera = new THREE.PerspectiveCamera(34, w / h, 0.05, 10);
  camera.position.set(0, 0.305, 0.68);

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(w, h);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  el.container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.285, 0.025);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minDistance = 0.30;
  controls.maxDistance = 1.25;
  controls.maxPolarAngle = Math.PI * 0.72;
  controls.minPolarAngle = Math.PI * 0.18;
  controls.update();

  // Three-point photographic studio lighting
  hemiLight = new THREE.HemisphereLight(0xfff4ea, 0x2a2f3a, 0.75);
  scene.add(hemiLight);

  keyLight = new THREE.DirectionalLight(0xfff2e3, 2.25);
  keyLight.position.set(0.9, 0.95, 1.35);
  scene.add(keyLight);

  fillLight = new THREE.DirectionalLight(0xb9d0eb, 0.85);
  fillLight.position.set(-1.1, 0.3, 0.8);
  scene.add(fillLight);

  rimLight = new THREE.DirectionalLight(0xffd2a8, 1.35);
  rimLight.position.set(-0.35, 0.85, -1.25);
  scene.add(rimLight);

  window.addEventListener('resize', onResize);
}

function onResize() {
  if (!renderer || !camera) return;
  const w = el.container.clientWidth;
  const h = el.container.clientHeight;
  if (!w || !h) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

function setLightingPreset(name) {
  if (name === 'dramatic') {
    hemiLight.intensity = 0.32;
    keyLight.intensity = 2.9;
    keyLight.position.set(1.25, 0.8, 0.7);
    fillLight.intensity = 0.35;
    rimLight.intensity = 2.2;
    rimLight.color.setHex(0xffc088);
  } else if (name === 'daylight') {
    hemiLight.intensity = 1.2;
    keyLight.intensity = 1.8;
    keyLight.position.set(0.4, 1.2, 1.4);
    fillLight.intensity = 1.1;
    rimLight.intensity = 0.7;
    rimLight.color.setHex(0xdce8ff);
  } else {
    // Portrait
    hemiLight.intensity = 0.75;
    keyLight.intensity = 2.25;
    keyLight.position.set(0.9, 0.95, 1.35);
    fillLight.intensity = 0.85;
    rimLight.intensity = 1.35;
    rimLight.color.setHex(0xffd2a8);
  }
}

// ---------------------------------------------------------------------------
// GNM-v4 Three.js Mesh Setup & Shading
// ---------------------------------------------------------------------------
function buildGNMMeshes() {
  const V = solver.numVertices;
  const initVerts = solver.evaluate(displayIdentity, smoothedExpression, jointRotations, zeroTranslation);
  const initNormals = solver.computeNormals(initVerts);

  const posAttr = new THREE.BufferAttribute(initVerts, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(initNormals, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  colorAttr = new THREE.BufferAttribute(new Float32Array(V * 3), 3);

  // Outer skin mesh (skin + lips + mouth_sock)
  const skinGeo = new THREE.BufferGeometry();
  skinGeo.setAttribute('position', posAttr);
  skinGeo.setAttribute('normal', normAttr);
  skinGeo.setAttribute('color', colorAttr);
  skinGeo.setIndex(new THREE.BufferAttribute(solver.skinTriangles, 1));
  sharedGeo = skinGeo;

  // Internal anatomy mesh (sclera, iris, pupil, teeth, gums, tongue)
  const innerGeo = new THREE.BufferGeometry();
  innerGeo.setAttribute('position', posAttr);
  innerGeo.setAttribute('normal', normAttr);
  innerGeo.setAttribute('color', colorAttr);
  innerGeo.setIndex(new THREE.BufferAttribute(solver.innerTriangles, 1));

  // Glossy cornea shell (eye_exteriors)
  const corneaGeo = new THREE.BufferGeometry();
  corneaGeo.setAttribute('position', posAttr);
  corneaGeo.setAttribute('normal', normAttr);
  corneaGeo.setIndex(new THREE.BufferAttribute(solver.corneaTriangles, 1));

  skinMat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.56,
    metalness: 0.0,
    sheen: 0.25,
    sheenRoughness: 0.7,
    sheenColor: new THREE.Color(0xffe5d4),
    side: THREE.FrontSide,
  });

  innerMat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.24,
    metalness: 0.0,
    clearcoat: 0.55,
    clearcoatRoughness: 0.14,
  });

  corneaMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.04,
    metalness: 0.0,
    transparent: true,
    opacity: 0.2,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    depthWrite: false,
  });

  skinMesh = new THREE.Mesh(skinGeo, skinMat);
  innerMesh = new THREE.Mesh(innerGeo, innerMat);
  corneaMesh = new THREE.Mesh(corneaGeo, corneaMat);

  skinMesh.frustumCulled = false;
  innerMesh.frustumCulled = false;
  corneaMesh.frustumCulled = false;

  scene.add(innerMesh);
  scene.add(corneaMesh);
  scene.add(skinMesh);

  fedoraRig = createFedoraRig(THREE);
  fedoraRig.setStyle(fedoraState.style);
  scene.add(fedoraRig.group);

  cigaretteRig = createCigaretteRig(THREE);
  scene.add(cigaretteRig.group);

  applyRenderMode(currentRenderMode);
}

function hexToLinearRgb(hex) {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
}

function updateVertexColors() {
  if (!solver || !colorAttr) return;
  const parts = solver.partIds;
  const arr = colorAttr.array;
  const V = solver.numVertices;

  const skin = hexToLinearRgb(currentSkinHex);
  const iris = hexToLinearRgb(currentIrisHex);

  // Subtle natural lip color derived from skin tone
  const lip = [
    Math.min(1, skin[0] * 0.92 + 0.14),
    skin[1] * 0.62,
    skin[2] * 0.62,
  ];
  const mouthCavity = [skin[0] * 0.16, skin[1] * 0.08, skin[2] * 0.09];
  const sclera = [0.91, 0.89, 0.86];
  const pupil = [0.015, 0.015, 0.02];
  const teeth = [0.92, 0.89, 0.81];
  const gums = [0.76, 0.34, 0.36];
  const tongue = [0.74, 0.29, 0.32];

  // Clay & Anatomy palettes
  const clayBase = hexToLinearRgb('#cfc4b6');

  for (let v = 0; v < V; v++) {
    const p = parts[v];
    const i3 = v * 3;
    let rgb;

    if (currentRenderMode === 'clay') {
      if (p === 2 || p === 6) rgb = [clayBase[0] * 0.6 + 0.38, clayBase[1] * 0.6 + 0.38, clayBase[2] * 0.6 + 0.38];
      else if (p === 3 || p === 4) rgb = [clayBase[0] * 0.48, clayBase[1] * 0.48, clayBase[2] * 0.48];
      else if (p === 7 || p === 8 || p === 9) rgb = [clayBase[0] * 0.68, clayBase[1] * 0.68, clayBase[2] * 0.68];
      else rgb = clayBase;
    } else if (currentRenderMode === 'anatomy') {
      if (p === 0) rgb = [0.32, 0.56, 0.78];       // skin
      else if (p === 1) rgb = [0.78, 0.46, 0.48];  // lips
      else if (p === 2) rgb = [0.94, 0.94, 0.96];  // sclera
      else if (p === 3) rgb = [0.92, 0.64, 0.18];  // iris
      else if (p === 4) rgb = [0.04, 0.04, 0.06];  // pupil
      else if (p === 6) rgb = [0.95, 0.93, 0.82];  // teeth
      else if (p === 7) rgb = [0.90, 0.42, 0.48];  // gums
      else if (p === 8) rgb = [0.24, 0.80, 0.74];  // tongue
      else if (p === 9) rgb = [0.85, 0.52, 0.18];  // mouth sock
      else rgb = [0.32, 0.56, 0.78];
    } else if (currentRenderMode === 'xray') {
      if (p === 0 || p === 1 || p === 9) rgb = [0.76, 0.82, 0.88];
      else if (p === 2) rgb = [0.95, 0.95, 0.95];
      else if (p === 3) rgb = iris;
      else if (p === 4) rgb = pupil;
      else if (p === 6) rgb = [0.96, 0.94, 0.84];
      else if (p === 7) rgb = [0.86, 0.38, 0.42];
      else if (p === 8) rgb = [0.84, 0.32, 0.38];
      else rgb = [0.76, 0.82, 0.88];
    } else {
      // natural or wireframe
      if (p === 0) rgb = skin;
      else if (p === 1) rgb = lip;
      else if (p === 2) rgb = sclera;
      else if (p === 3) rgb = iris;
      else if (p === 4) rgb = pupil;
      else if (p === 6) rgb = teeth;
      else if (p === 7) rgb = gums;
      else if (p === 8) rgb = tongue;
      else if (p === 9) rgb = mouthCavity;
      else rgb = skin;
    }

    arr[i3] = rgb[0];
    arr[i3 + 1] = rgb[1];
    arr[i3 + 2] = rgb[2];
  }
  colorAttr.needsUpdate = true;
}

function applyRenderMode(mode) {
  currentRenderMode = mode;
  document.querySelectorAll('.render-mode').forEach((btn) => {
    btn.classList.toggle('selected', btn.dataset.mode === mode);
  });

  if (!skinMat) return;
  const isWire = mode === 'wireframe';
  const isXray = mode === 'xray';

  skinMat.wireframe = isWire;
  innerMat.wireframe = isWire;
  corneaMesh.visible = !isWire && mode !== 'clay';

  if (isXray) {
    skinMat.transparent = true;
    skinMat.opacity = 0.24;
    skinMat.depthWrite = false;
    skinMat.roughness = 0.35;
  } else {
    skinMat.transparent = false;
    skinMat.opacity = 1.0;
    skinMat.depthWrite = true;
    skinMat.roughness = mode === 'clay' ? 0.72 : 0.54;
  }
  skinMat.needsUpdate = true;
  updateVertexColors();
}

// ---------------------------------------------------------------------------
// MediaPipe Face Landmarker Loading & Webcam Loop
// ---------------------------------------------------------------------------
async function ensureMediaPipe() {
  if (mpModule) return mpModule;
  setStatus('Loading face tracker...', 'scanning');
  mpModule = await import('/vendor/mediapipe/vision_bundle.mjs');
  return mpModule;
}

async function getVideoLandmarker() {
  if (videoLandmarker) return videoLandmarker;
  const { FilesetResolver, FaceLandmarker } = await ensureMediaPipe();
  const fileset = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');
  videoLandmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: '/models/face_landmarker.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return videoLandmarker;
}

async function getImageLandmarker() {
  if (imageLandmarker) return imageLandmarker;
  const { FilesetResolver, FaceLandmarker } = await ensureMediaPipe();
  const fileset = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');
  imageLandmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: '/models/face_landmarker.task',
      delegate: 'GPU',
    },
    runningMode: 'IMAGE',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  return imageLandmarker;
}

async function startWebcam() {
  if (webcamActive) {
    stopWebcam();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast('Camera unavailable in this browser — try the Photo button instead.', 4500);
    return;
  }

  el.btnWebcam.disabled = true;
  el.btnWebcamLabel.textContent = 'Starting...';

  try {
    const [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      }),
      getVideoLandmarker(),
    ]);

    webcamStream = stream;
    el.webcamVideo.srcObject = stream;
    await el.webcamVideo.play();

    webcamActive = true;
    lastVideoTime = -1;
    el.webcamPip.classList.remove('hidden');
    el.btnWebcam.classList.remove('primary');
    el.btnWebcam.classList.add('active');
    el.btnWebcamLabel.textContent = 'Stop Webcam';
    el.btnScanFace.disabled = false;
    presetExpression = null;
    setStatus('Webcam live', 'live');
    showToast('Webcam live — click "Scan My Face" to capture your proportions!', 3800);
  } catch (err) {
    console.error('Webcam init error:', err);
    const reason = err?.name === 'NotAllowedError'
      ? 'Camera permission denied. Allow camera access or use the Photo button.'
      : 'Could not access webcam. Check camera connection or use the Photo button.';
    showToast(reason, 4800);
    setStatus('Ready (no camera)');
    el.btnWebcamLabel.textContent = 'Start Webcam';
  } finally {
    el.btnWebcam.disabled = false;
  }
}

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  el.webcamVideo.srcObject = null;
  webcamActive = false;
  isScanning = false;
  latestLandmarks = null;
  el.webcamPip.classList.add('hidden');
  el.btnWebcam.classList.remove('active');
  el.btnWebcam.classList.add('primary');
  el.btnWebcamLabel.textContent = 'Start Webcam';
  el.btnScanFace.disabled = true;
  targetPose = { pitch: 0, yaw: 0, roll: 0, gazePitch: 0, gazeYaw: 0 };
  if (targetExpression) targetExpression.fill(0);
  setStatus('Studio ready');
}

function drawLandmarksPiP(landmarks, tongue) {
  const canvas = el.landmarkOverlay;
  const video = el.webcamVideo;
  if (!showLandmarkOverlay || !landmarks) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth || 320;
    canvas.height = video.videoHeight || 240;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = isScanning ? '#d49b6a' : 'rgba(212, 155, 106, 0.85)';
  for (let i = 0; i < MEDIAPIPE_TO_IBUG68.length; i++) {
    const lm = landmarks[MEDIAPIPE_TO_IBUG68[i]];
    const x = lm.x * canvas.width;
    const y = lm.y * canvas.height;
    ctx.beginPath();
    ctx.arc(x, y, isScanning ? 2.4 : 1.7, 0, Math.PI * 2);
    ctx.fill();
  }

  // Highlight detected tongue tip on PiP
  if (tongue && tongue.detected && tongue.out > 0.1) {
    const tx = tongue.cx * canvas.width;
    const ty = tongue.cy * canvas.height;
    ctx.beginPath();
    ctx.arc(tx, ty, 4.5 + tongue.out * 3.5, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(240, 105, 130, 0.85)';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function processWebcamFrame(now) {
  if (!webcamActive || !videoLandmarker || el.webcamVideo.readyState < 2) return;
  const vTime = el.webcamVideo.currentTime;
  if (vTime === lastVideoTime) return;
  lastVideoTime = vTime;

  const result = videoLandmarker.detectForVideo(el.webcamVideo, now);

  // FPS counter
  fpsFrames++;
  if (now - fpsLastTime > 700) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsLastTime));
    el.webcamFps.textContent = `${fps} FPS`;
    fpsFrames = 0;
    fpsLastTime = now;
  }

  const landmarks = result.faceLandmarks?.[0];
  latestLandmarks = landmarks || null;

  if (!landmarks) {
    latestTongue = { out: 0, left: 0, right: 0, up: 0, down: 0, cx: 0, cy: 0, detected: false };
    drawLandmarksPiP(null, null);
    return;
  }

  // 1. Live Blendshapes -> GNM-v4 68 OpenXR Expressions + Gaze
  let gaze = { gazePitch: 0, gazeYaw: 0 };
  let jawOpenScore = 0;
  if (result.faceBlendshapes?.[0]?.categories) {
    const cats = result.faceBlendshapes[0].categories;
    for (let i = 0; i < cats.length; i++) {
      if (cats[i].categoryName === 'jawOpen') {
        jawOpenScore = cats[i].score;
        break;
      }
    }
    if (mirrorExpressions) {
      gaze = mapBlendshapesToGNM(
        cats,
        solver.expressionIndex,
        targetExpression,
        mirrorCamera,
        expressionIntensity
      );
    } else {
      targetExpression.fill(0);
    }

    // 1b. Live Webcam Tongue Detection (MediaPipe doesn't provide tongue blendshapes)
    if (mirrorExpressions && trackTongueWebcam) {
      latestTongue = detectTongueFromVideo(
        el.webcamVideo,
        landmarks,
        jawOpenScore,
        mirrorCamera,
        tongueSensitivity
      );
      const setExpr = (name, val) => {
        const idx = solver.expressionIndex.get(name);
        if (idx !== undefined) targetExpression[idx] = val;
      };
      setExpr('tongue_out', latestTongue.out);
      setExpr('tongue_left', latestTongue.left);
      setExpr('tongue_right', latestTongue.right);
      setExpr('tongue_up', latestTongue.up);
      setExpr('tongue_down', latestTongue.down);

      // Keep jaw open enough so sticking tongue out clears teeth cleanly
      if (latestTongue.out > 0.2) {
        const jawIdx = solver.expressionIndex.get('jaw_drop');
        if (jawIdx !== undefined) {
          targetExpression[jawIdx] = Math.max(targetExpression[jawIdx], latestTongue.out * 0.42);
        }
      }
    } else {
      latestTongue = { out: 0, left: 0, right: 0, up: 0, down: 0, cx: 0, cy: 0, detected: false };
    }

    updateTelemetryMeters(cats, latestTongue.out);
  }

  drawLandmarksPiP(landmarks, latestTongue);

  // 2. Live Head Pose & Subtle Translation -> GNM-v4 Neck & Head Joints
  if (mirrorPose) {
    const aspect = (el.webcamVideo.videoWidth || 640) / (el.webcamVideo.videoHeight || 480);
    const pose = extractHeadPoseFromLandmarks(landmarks, aspect, mirrorCamera);
    targetPose.pitch = pose.pitch;
    targetPose.yaw = pose.yaw;
    targetPose.roll = pose.roll;
    targetPose.tx = pose.tx;
    targetPose.ty = pose.ty;
    targetPose.gazePitch = gaze.gazePitch;
    targetPose.gazeYaw = gaze.gazeYaw;
  } else {
    targetPose.pitch = 0;
    targetPose.yaw = 0;
    targetPose.roll = 0;
    targetPose.tx = 0;
    targetPose.ty = 0;
    targetPose.gazePitch = 0;
    targetPose.gazeYaw = 0;
  }

  // 3. Multi-frame Face Scan Capture
  if (isScanning) {
    const aspect = (el.webcamVideo.videoWidth || 640) / (el.webcamVideo.videoHeight || 480);
    const pts68 = extractIbug68FromMediaPipe(landmarks, aspect);
    for (let i = 0; i < pts68.length; i++) {
      scanAccum[i] += pts68[i];
    }
    scanCount++;
    el.scanBarFill.style.width = `${Math.round((scanCount / SCAN_TARGET_FRAMES) * 100)}%`;

    if (scanCount >= SCAN_TARGET_FRAMES) {
      finishFaceScan(el.webcamVideo, landmarks);
    }
  }
}

function startFaceScan() {
  if (!webcamActive) {
    showToast('Start your webcam first (or upload a Photo).');
    return;
  }
  isScanning = true;
  scanAccum = new Float64Array(68 * 3);
  scanCount = 0;
  el.scanBarFill.style.width = '0%';
  el.scanOverlay.classList.add('active');
  setStatus('Scanning face...', 'scanning');
}

function finishFaceScan(sourceEl, landmarks) {
  isScanning = false;
  el.scanOverlay.classList.remove('active');

  const avgPts = new Float64Array(68 * 3);
  for (let i = 0; i < avgPts.length; i++) {
    avgPts[i] = scanAccum[i] / Math.max(1, scanCount);
  }

  applyFittedFace(avgPts, sourceEl, landmarks, 'webcam');
}

function applyFittedFace(pts68, sourceEl, landmarks, sourceLabel) {
  const { identity, rmsMm } = solver.fitIdentityFromLandmarks68(pts68);
  baseIdentity.set(identity);
  hasScannedFace = true;

  // Sample natural skin tone from photo/webcam
  const sampled = sampleSkinToneFromVideo(sourceEl, landmarks);
  if (sampled) {
    sampledWebcamSkinHex = sampled;
    currentSkinHex = sampled;
    updateVertexColors();
    highlightSwatch(el.skinSwatches, null);
  }

  // Generate a guaranteed-distinct target new face ready to morph into!
  targetNewIdentity = solver.generateNewIdentity(baseIdentity, 1.05);
  sculptOffsets.fill(0);
  syncSculptSlidersFromOffsets();

  // Show user's reconstructed face at 0% morph first so they see the scan worked
  setMorphValue(0);
  el.morphLeftLabel.textContent = 'My Scanned Face';
  el.scanStatusNote.innerHTML =
    `Face captured from ${sourceLabel} (<strong>${rmsMm.toFixed(1)} mm</strong> landmark fit). ` +
    `Click <strong>Build New Face</strong> or drag the Morph slider to transform into a brand-new identity.`;

  setStatus(webcamActive ? 'Webcam live' : 'Photo scanned', webcamActive ? 'live' : '');
  showToast('Face scanned into GNM-v4! Now click "Build New Face" or drag Morph.', 4200);
}

async function handlePhotoUpload(event) {
  const file = event.target.files?.[0];
  event.target.value = '';
  if (!file || !solver) return;

  setStatus('Analyzing photo...', 'scanning');
  showToast('Analyzing uploaded photo...');

  try {
    const img = new Image();
    img.src = URL.createObjectURL(file);
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = rej;
    });

    const landmarker = await getImageLandmarker();
    const result = landmarker.detect(img);
    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks) {
      showToast('No face detected in that photo. Try a clear front-facing portrait.', 4200);
      setStatus(webcamActive ? 'Webcam live' : 'Studio ready', webcamActive ? 'live' : '');
      URL.revokeObjectURL(img.src);
      return;
    }

    const aspect = img.naturalWidth / img.naturalHeight;
    const pts68 = extractIbug68FromMediaPipe(landmarks, aspect);
    applyFittedFace(pts68, img, landmarks, 'photo');

    // Also mirror the photo's expression if webcam isn't running
    if (!webcamActive && result.faceBlendshapes?.[0]?.categories) {
      mapBlendshapesToGNM(
        result.faceBlendshapes[0].categories,
        solver.expressionIndex,
        targetExpression,
        false,
        expressionIntensity
      );
      presetExpression = new Float32Array(targetExpression);
    }

    URL.revokeObjectURL(img.src);
  } catch (err) {
    console.error('Photo scan error:', err);
    showToast('Could not analyze photo. Please try a JPG or PNG portrait.', 4000);
    setStatus(webcamActive ? 'Webcam live' : 'Studio ready', webcamActive ? 'live' : '');
  }
}

// ---------------------------------------------------------------------------
// Identity Generators, Morph & Slots
// ---------------------------------------------------------------------------
function setMorphValue(percent) {
  const clamped = Math.max(-100, Math.min(175, Math.round(percent)));
  morphFactor = clamped / 100;
  el.sliderMorph.value = String(clamped);

  if (clamped === 0) {
    el.morphReadout.textContent = hasScannedFace ? 'My Face 100%' : 'Neutral Base';
  } else if (clamped < 0) {
    el.morphReadout.textContent = `Anti-Face ${clamped}%`;
  } else if (clamped > 100) {
    el.morphReadout.textContent = `Caricature ${clamped}%`;
  } else if (clamped === 100) {
    el.morphReadout.textContent = 'New Face 100%';
  } else {
    el.morphReadout.textContent = `Blend ${clamped}%`;
  }
}

function buildNewFace(mode = 'random') {
  if (!solver) return;
  activeSlotIndex = -1;
  updateSlotsUI();

  if (mode === 'reset') {
    baseIdentity.fill(0);
    targetNewIdentity.fill(0);
    sculptOffsets.fill(0);
    hasScannedFace = false;
    el.morphLeftLabel.textContent = 'Neutral Base';
    syncSculptSlidersFromOffsets();
    setMorphValue(0);
    showToast('Reset to neutral GNM-v4 template.');
    return;
  }

  if (mode === 'opposite') {
    const source = hasScannedFace ? baseIdentity : targetNewIdentity;
    for (let k = 0; k < solver.numIdentity; k++) {
      targetNewIdentity[k] = Math.max(-2.5, Math.min(2.5, -source[k] * 1.15));
    }
    setMorphValue(100);
    showToast('Built opposite GNM-v4 identity.');
    return;
  }

  if (mode === 'sibling') {
    const fresh = solver.generateNewIdentity(hasScannedFace ? baseIdentity : null, 0.95);
    targetNewIdentity.set(fresh);
    setMorphValue(hasScannedFace ? 48 : 100);
    showToast(hasScannedFace ? 'Remixed a sibling blend from your face!' : 'Generated a fresh GNM-v4 face!');
    return;
  }

  // Default: brand-new distinct person
  targetNewIdentity = solver.generateNewIdentity(hasScannedFace ? baseIdentity : targetNewIdentity, 1.05);
  sculptOffsets.fill(0);
  syncSculptSlidersFromOffsets();
  setMorphValue(100);
  showToast('Built a brand-new GNM-v4 3D face!');
}

function getDesiredIdentity(out) {
  const N = solver.numIdentity;
  for (let k = 0; k < N; k++) {
    const base = baseIdentity[k];
    const blended = base + morphFactor * (targetNewIdentity[k] - base) + sculptOffsets[k];
    out[k] = Math.max(-3.4, Math.min(3.4, blended));
  }
}

function saveCurrentToSlot() {
  if (!solver) return;
  let slot = savedSlots.findIndex((s) => s === null);
  if (slot === -1) slot = (activeSlotIndex + 1) % savedSlots.length;
  const snapshot = new Float32Array(solver.numIdentity);
  getDesiredIdentity(snapshot);
  savedSlots[slot] = {
    identity: snapshot,
    skinHex: currentSkinHex,
    irisHex: currentIrisHex,
    label: hasScannedFace && morphFactor === 0 ? 'Me' : `Face ${slot + 1}`,
  };
  activeSlotIndex = slot;
  updateSlotsUI();
  showToast(`Saved current face to Slot #${slot + 1}`);
}

function loadSlot(index) {
  const slot = savedSlots[index];
  if (!slot) {
    saveCurrentToSlot();
    return;
  }
  targetNewIdentity.set(slot.identity);
  sculptOffsets.fill(0);
  syncSculptSlidersFromOffsets();
  currentSkinHex = slot.skinHex;
  currentIrisHex = slot.irisHex;
  updateVertexColors();
  setMorphValue(100);
  activeSlotIndex = index;
  updateSlotsUI();
  showToast(`Loaded ${slot.label}`);
}

function updateSlotsUI() {
  el.slotsRow.querySelectorAll('.slot-btn').forEach((btn, idx) => {
    const slot = savedSlots[idx];
    btn.classList.toggle('filled', Boolean(slot));
    btn.classList.toggle('active', idx === activeSlotIndex);
    btn.innerHTML = slot
      ? `<strong>#${idx + 1}</strong><span>${slot.label}</span>`
      : `<strong>#${idx + 1}</strong><span>Empty</span>`;
  });
}

// ---------------------------------------------------------------------------
// Telemetry & Idle Animation
// ---------------------------------------------------------------------------
function updateTelemetryMeters(cats, tongueOutScore = 0) {
  const map = Object.create(null);
  for (let i = 0; i < cats.length; i++) map[cats[i].categoryName] = cats[i].score;
  const smile = Math.min(1, ((map.mouthSmileLeft || 0) + (map.mouthSmileRight || 0)) * 0.5);
  const jaw = Math.min(1, map.jawOpen || 0);
  const brow = Math.min(1, map.browInnerUp || 0);
  const tongue = Math.min(1, tongueOutScore);

  el.meterSmile.style.width = `${Math.round(smile * 100)}%`;
  el.meterJaw.style.width = `${Math.round(jaw * 100)}%`;
  el.meterBrow.style.width = `${Math.round(brow * 100)}%`;
  if (el.meterTongue) el.meterTongue.style.width = `${Math.round(tongue * 100)}%`;
}

function applyExpressionPreset(name) {
  if (!solver) return;
  const map = EXPRESSION_PRESETS[name] || {};
  presetExpression = new Float32Array(solver.numExpression);
  Object.entries(map).forEach(([k, v]) => {
    const idx = solver.expressionIndex.get(k);
    if (idx !== undefined) presetExpression[idx] = v;
  });
  if (name === 'neutral') {
    presetExpression = null;
    resetTongueSliders();
  }
  document.querySelectorAll('.preset-expr').forEach((b) => {
    b.classList.toggle('selected', b.dataset.preset === name);
  });
}

function resetTongueSliders() {
  tongueManual = { out: 0, lr: 0, ud: 0 };
  el.sliderTongueOut.value = '0';
  el.sliderTongueLr.value = '0';
  el.sliderTongueUd.value = '0';
  el.valTongueOut.textContent = '0.00';
  el.valTongueLr.textContent = '0.00';
  el.valTongueUd.textContent = '0.00';
}

// ---------------------------------------------------------------------------
// Main 60 FPS Animation Loop
// ---------------------------------------------------------------------------
let desiredIdScratch = null;

function animate(now) {
  requestAnimationFrame(animate);
  if (!solver) return;

  // 1. Process webcam frame if live
  processWebcamFrame(now);

  // 2. Smoothly interpolate identity (gives silky morph when generating new faces)
  getDesiredIdentity(desiredIdScratch);
  const idLerp = 0.14;
  for (let k = 0; k < solver.numIdentity; k++) {
    displayIdentity[k] += (desiredIdScratch[k] - displayIdentity[k]) * idLerp;
  }

  // 3. Expression source: webcam OR preset + gentle idle blink
  const exprAlpha = 1.0 - smoothingAlpha;
  const exprSource = webcamActive ? targetExpression : (presetExpression || targetExpression);
  if (!webcamActive && !presetExpression) {
    targetExpression.fill(0);
    // Natural periodic blink in idle mode
    if (now > nextBlinkTime) {
      blinkStartTime = now;
      nextBlinkTime = now + 2800 + Math.random() * 2400;
    }
    if (blinkStartTime > 0) {
      const dt = (now - blinkStartTime) / 170;
      if (dt < 1.0) {
        const b = Math.sin(dt * Math.PI);
        const lIdx = solver.expressionIndex.get('eyes_closed_l');
        const rIdx = solver.expressionIndex.get('eyes_closed_r');
        if (lIdx !== undefined) targetExpression[lIdx] = b;
        if (rIdx !== undefined) targetExpression[rIdx] = b;
      } else {
        blinkStartTime = -1;
      }
    }
    // Gentle subtle breathing sway in idle mode
    targetPose.yaw = Math.sin(now * 0.00055) * 0.08;
    targetPose.pitch = Math.sin(now * 0.00041) * 0.035;
    targetPose.roll = Math.cos(now * 0.00037) * 0.02;
    targetPose.gazeYaw = Math.sin(now * 0.00075) * 0.06;
    targetPose.gazePitch = 0;
  }

  // Add manual tongue controls on top (screen-intuitive left/right + jaw clearance)
  const jawIdx = solver.expressionIndex.get('jaw_drop');
  const tOutIdx = solver.expressionIndex.get('tongue_out');
  const tLeftIdx = solver.expressionIndex.get('tongue_left');
  const tRightIdx = solver.expressionIndex.get('tongue_right');
  const tUpIdx = solver.expressionIndex.get('tongue_up');
  const tDownIdx = solver.expressionIndex.get('tongue_down');

  for (let k = 0; k < solver.numExpression; k++) {
    let targetVal = exprSource ? exprSource[k] : 0;
    if (k === jawIdx && tongueManual.out > 0.15) {
      targetVal = Math.max(targetVal, tongueManual.out * 0.42);
    }
    if (k === tOutIdx) targetVal = Math.max(targetVal, tongueManual.out);
    if (k === tRightIdx && tongueManual.lr < 0) targetVal = Math.max(targetVal, -tongueManual.lr);
    if (k === tLeftIdx && tongueManual.lr > 0) targetVal = Math.max(targetVal, tongueManual.lr);
    if (k === tUpIdx && tongueManual.ud > 0) targetVal = Math.max(targetVal, tongueManual.ud);
    if (k === tDownIdx && tongueManual.ud < 0) targetVal = Math.max(targetVal, -tongueManual.ud);

    smoothedExpression[k] += (targetVal - smoothedExpression[k]) * exprAlpha;
  }

  // 4. Smooth head & eyeball joint rotations + subtle head translation
  const poseAlpha = Math.max(0.12, exprAlpha * 0.85);
  smoothedPose.pitch += (targetPose.pitch - smoothedPose.pitch) * poseAlpha;
  smoothedPose.yaw += (targetPose.yaw - smoothedPose.yaw) * poseAlpha;
  smoothedPose.roll += (targetPose.roll - smoothedPose.roll) * poseAlpha;
  smoothedPose.gazePitch += (targetPose.gazePitch - smoothedPose.gazePitch) * poseAlpha;
  smoothedPose.gazeYaw += (targetPose.gazeYaw - smoothedPose.gazeYaw) * poseAlpha;
  smoothedPose.tx += ((webcamActive ? targetPose.tx : 0) - smoothedPose.tx) * poseAlpha;
  smoothedPose.ty += ((webcamActive ? targetPose.ty : 0) - smoothedPose.ty) * poseAlpha;

  headTranslation[0] = smoothedPose.tx;
  headTranslation[1] = smoothedPose.ty;
  headTranslation[2] = 0;

  // Split head pose naturally: 35% neck (joint 0), 65% head (joint 1), eyes (joints 2 & 3)
  eulerYXZToAxisAngle(smoothedPose.pitch * 0.35, smoothedPose.yaw * 0.35, smoothedPose.roll * 0.35, jointRotations, 0);
  eulerYXZToAxisAngle(smoothedPose.pitch * 0.65, smoothedPose.yaw * 0.65, smoothedPose.roll * 0.65, jointRotations, 3);
  eulerYXZToAxisAngle(smoothedPose.gazePitch, smoothedPose.gazeYaw, 0, jointRotations, 6);
  eulerYXZToAxisAngle(smoothedPose.gazePitch, smoothedPose.gazeYaw, 0, jointRotations, 9);

  // 5. Evaluate GNM-v4 mesh
  solver.evaluate(displayIdentity, smoothedExpression, jointRotations, headTranslation);

  // 6. Anchor 3D cigarette INSIDE lip seam and smoothly wrap upper/lower lips around it
  //    (runs BEFORE computeNormals so studio shading catches the curved lip contact!)
  if (cigaretteRig) {
    const puckerLIdx = solver.expressionIndex.get('lip_pucker_l');
    const puckerRIdx = solver.expressionIndex.get('lip_pucker_r');
    const puckerVal = (
      (puckerLIdx !== undefined ? smoothedExpression[puckerLIdx] : 0) +
      (puckerRIdx !== undefined ? smoothedExpression[puckerRIdx] : 0)
    ) * 0.5;
    const jawVal = jawIdx !== undefined ? smoothedExpression[jawIdx] : 0;

    cigaretteRig.updateAndWrapLips(solver, now, {
      visible: cigState.visible,
      side: cigState.side,
      smokeEnabled: cigState.smokeEnabled && cigState.visible,
      jawDrop: jawVal,
      pucker: puckerVal,
      wireframe: currentRenderMode === 'wireframe',
    });
  }

  // Recompute smooth vertex normals AFTER lip wrap and upload to GPU
  solver.computeNormals();
  sharedGeo.attributes.position.needsUpdate = true;
  sharedGeo.attributes.normal.needsUpdate = true;

  // 7. Fit and rigidly follow GNM-v4 head joint with the 3D fedora
  if (fedoraRig) {
    fedoraRig.updateFitAndPose(solver, {
      visible: fedoraState.visible,
      scaleMul: fedoraState.scaleMul,
      tiltPitchDeg: fedoraState.pitchDeg,
      tiltRollDeg: fedoraState.rollDeg,
      wireframe: currentRenderMode === 'wireframe',
    });
  }

  controls.update();
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------------------
// UI Wiring
// ---------------------------------------------------------------------------
function highlightSwatch(container, activeHex) {
  container.querySelectorAll('.swatch').forEach((s) => {
    s.classList.toggle('selected', s.dataset.hex === activeHex);
  });
}

function buildDynamicControls() {
  // Sculpting sliders
  el.sculptSliders.innerHTML = '';
  SCULPT_DEFS.forEach((def) => {
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML = `
      <div class="slider-head">
        <span>${def.label}</span>
        <span id="sculpt-val-${def.mode}">0.00</span>
      </div>
      <input id="sculpt-in-${def.mode}" type="range" min="-250" max="250" value="0" />
    `;
    const input = row.querySelector('input');
    const valSpan = row.querySelector(`#sculpt-val-${def.mode}`);
    input.addEventListener('input', () => {
      const v = Number(input.value) / 100;
      sculptOffsets[def.mode] = v;
      valSpan.textContent = (v >= 0 ? '+' : '') + v.toFixed(2);
    });
    el.sculptSliders.appendChild(row);
  });

  // Fedora style swatches
  FEDORA_STYLES.forEach((item) => {
    const btn = document.createElement('button');
    btn.className = 'swatch' + (item.id === fedoraState.style ? ' selected' : '');
    btn.style.background = item.swatch;
    btn.title = item.name;
    btn.dataset.hex = item.id;
    btn.addEventListener('click', () => {
      fedoraState.style = item.id;
      if (fedoraRig) fedoraRig.setStyle(item.id);
      if (el.valFedoraStyle) el.valFedoraStyle.textContent = item.name;
      highlightSwatch(el.fedoraSwatches, item.id);
    });
    el.fedoraSwatches.appendChild(btn);
  });

  // Skin swatches
  SKIN_PALETTE.forEach((item) => {
    const btn = document.createElement('button');
    btn.className = 'swatch' + (item.hex === currentSkinHex ? ' selected' : '');
    btn.style.background = item.hex;
    btn.title = item.name;
    btn.dataset.hex = item.hex;
    btn.addEventListener('click', () => {
      currentSkinHex = item.hex;
      highlightSwatch(el.skinSwatches, item.hex);
      updateVertexColors();
    });
    el.skinSwatches.appendChild(btn);
  });

  // Iris swatches
  IRIS_PALETTE.forEach((item) => {
    const btn = document.createElement('button');
    btn.className = 'swatch' + (item.hex === currentIrisHex ? ' selected' : '');
    btn.style.background = item.hex;
    btn.title = item.name;
    btn.dataset.hex = item.hex;
    btn.addEventListener('click', () => {
      currentIrisHex = item.hex;
      highlightSwatch(el.irisSwatches, item.hex);
      updateVertexColors();
    });
    el.irisSwatches.appendChild(btn);
  });
}

function syncSculptSlidersFromOffsets() {
  SCULPT_DEFS.forEach((def) => {
    const input = document.getElementById(`sculpt-in-${def.mode}`);
    const valSpan = document.getElementById(`sculpt-val-${def.mode}`);
    if (input && valSpan) {
      const v = sculptOffsets[def.mode] || 0;
      input.value = String(Math.round(v * 100));
      valSpan.textContent = (v >= 0 ? '+' : '') + v.toFixed(2);
    }
  });
}

function bindEvents() {
  // Tabs
  document.querySelectorAll('.tab-btn').forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((t) => {
        t.classList.toggle('active', t === tab);
        t.setAttribute('aria-selected', String(t === tab));
      });
      document.querySelectorAll('.tab-pane').forEach((pane) => {
        pane.classList.toggle('active', pane.id === `tab-${target}`);
      });
    });
  });

  // Dock buttons
  el.btnWebcam.addEventListener('click', startWebcam);
  el.btnScanFace.addEventListener('click', startFaceScan);
  el.btnNewFace.addEventListener('click', () => buildNewFace('random'));
  el.photoUploadInput.addEventListener('change', handlePhotoUpload);

  const syncFedoraToggle = (visible) => {
    fedoraState.visible = visible;
    el.toggleFedora.checked = visible;
    el.btnFedora.classList.toggle('active', visible);
  };
  el.btnFedora.addEventListener('click', () => {
    syncFedoraToggle(!fedoraState.visible);
    showToast(fedoraState.visible ? 'Fedora on!' : 'Fedora removed.');
  });
  el.toggleFedora.addEventListener('change', () => {
    syncFedoraToggle(el.toggleFedora.checked);
  });
  el.sliderFedoraPitch.addEventListener('input', () => {
    fedoraState.pitchDeg = Number(el.sliderFedoraPitch.value);
    el.valFedoraPitch.textContent = `${fedoraState.pitchDeg > 0 ? '+' : ''}${fedoraState.pitchDeg}°`;
  });
  el.sliderFedoraRoll.addEventListener('input', () => {
    fedoraState.rollDeg = Number(el.sliderFedoraRoll.value);
    el.valFedoraRoll.textContent = `${fedoraState.rollDeg > 0 ? '+' : ''}${fedoraState.rollDeg}°`;
  });
  el.sliderFedoraScale.addEventListener('input', () => {
    fedoraState.scaleMul = Number(el.sliderFedoraScale.value) / 100;
    el.valFedoraScale.textContent = `${fedoraState.scaleMul.toFixed(2)}x`;
  });

  const syncCigToggle = (visible) => {
    cigState.visible = visible;
    el.toggleCigarette.checked = visible;
    el.btnCigarette.classList.toggle('active', visible);
  };
  el.btnCigarette.addEventListener('click', () => {
    syncCigToggle(!cigState.visible);
    showToast(cigState.visible ? 'Anti-smoking prop on.' : 'Prop removed.');
  });
  el.toggleCigarette.addEventListener('change', () => {
    syncCigToggle(el.toggleCigarette.checked);
  });
  el.toggleCigSmoke.addEventListener('change', () => {
    cigState.smokeEnabled = el.toggleCigSmoke.checked;
  });
  document.querySelectorAll('.cig-side').forEach((btn) => {
    btn.addEventListener('click', () => {
      cigState.side = btn.dataset.side;
      document.querySelectorAll('.cig-side').forEach((b) => b.classList.toggle('selected', b === btn));
    });
  });

  el.btnExportObj.addEventListener('click', () => {
    if (!solver) return;
    const objText = solver.exportOBJ();
    const blob = new Blob([objText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gnm-v4-new-face.obj';
    a.click();
    URL.revokeObjectURL(url);
    showToast('Exported gnm-v4-new-face.obj (17,821 vertices)');
  });

  el.btnToggleMeshOverlay.addEventListener('click', () => {
    showLandmarkOverlay = !showLandmarkOverlay;
    el.btnToggleMeshOverlay.textContent = showLandmarkOverlay ? 'Points' : 'No Pts';
  });

  el.btnHidePip.addEventListener('click', () => {
    el.webcamPip.classList.add('hidden');
    showToast('Preview hidden (webcam still tracking).');
  });

  // Identity tab controls
  el.sliderMorph.addEventListener('input', () => setMorphValue(Number(el.sliderMorph.value)));
  el.btnGenNew.addEventListener('click', () => buildNewFace('random'));
  el.btnGenSibling.addEventListener('click', () => buildNewFace('sibling'));
  el.btnGenOpposite.addEventListener('click', () => buildNewFace('opposite'));
  el.btnGenReset.addEventListener('click', () => buildNewFace('reset'));

  el.btnSaveSlot.addEventListener('click', saveCurrentToSlot);
  el.slotsRow.querySelectorAll('.slot-btn').forEach((btn) => {
    btn.addEventListener('click', () => loadSlot(Number(btn.dataset.slot)));
  });

  el.btnZeroSculpt.addEventListener('click', () => {
    sculptOffsets.fill(0);
    syncSculptSlidersFromOffsets();
  });

  // Tracking tab controls
  el.toggleExpressions.addEventListener('change', () => {
    mirrorExpressions = el.toggleExpressions.checked;
  });
  el.togglePose.addEventListener('change', () => {
    mirrorPose = el.togglePose.checked;
  });
  el.toggleTongueTrack.addEventListener('change', () => {
    trackTongueWebcam = el.toggleTongueTrack.checked;
  });
  el.toggleMirror.addEventListener('change', () => {
    mirrorCamera = el.toggleMirror.checked;
    el.webcamVideoWrap.classList.toggle('mirrored', mirrorCamera);
  });
  el.sliderExprIntensity.addEventListener('input', () => {
    expressionIntensity = Number(el.sliderExprIntensity.value) / 100;
    el.valExprIntensity.textContent = `${expressionIntensity.toFixed(2)}x`;
  });
  el.sliderTongueSens.addEventListener('input', () => {
    tongueSensitivity = Number(el.sliderTongueSens.value) / 100;
    el.valTongueSens.textContent = `${tongueSensitivity.toFixed(2)}x`;
  });
  el.sliderSmoothing.addEventListener('input', () => {
    smoothingAlpha = Number(el.sliderSmoothing.value) / 100;
    el.valSmoothing.textContent = smoothingAlpha.toFixed(2);
  });

  // Tongue sliders
  el.sliderTongueOut.addEventListener('input', () => {
    tongueManual.out = Number(el.sliderTongueOut.value) / 100;
    el.valTongueOut.textContent = tongueManual.out.toFixed(2);
  });
  el.sliderTongueLr.addEventListener('input', () => {
    tongueManual.lr = Number(el.sliderTongueLr.value) / 100;
    el.valTongueLr.textContent = tongueManual.lr.toFixed(2);
  });
  el.sliderTongueUd.addEventListener('input', () => {
    tongueManual.ud = Number(el.sliderTongueUd.value) / 100;
    el.valTongueUd.textContent = tongueManual.ud.toFixed(2);
  });
  el.btnResetTongue.addEventListener('click', resetTongueSliders);

  document.querySelectorAll('.preset-expr').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (webcamActive) {
        showToast('Stop webcam or turn off Mirror Expressions to preview static presets.');
      }
      applyExpressionPreset(btn.dataset.preset);
    });
  });

  // Look & Anatomy controls
  document.querySelectorAll('.render-mode').forEach((btn) => {
    btn.addEventListener('click', () => applyRenderMode(btn.dataset.mode));
  });

  document.querySelectorAll('.light-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.light-preset').forEach((b) => b.classList.toggle('selected', b === btn));
      setLightingPreset(btn.dataset.light);
    });
  });

  el.btnMatchSkin.addEventListener('click', () => {
    if (webcamActive && latestLandmarks) {
      const hex = sampleSkinToneFromVideo(el.webcamVideo, latestLandmarks);
      if (hex) {
        sampledWebcamSkinHex = hex;
        currentSkinHex = hex;
        highlightSwatch(el.skinSwatches, null);
        updateVertexColors();
        showToast('Matched skin tone from live webcam.');
        return;
      }
    }
    if (sampledWebcamSkinHex) {
      currentSkinHex = sampledWebcamSkinHex;
      highlightSwatch(el.skinSwatches, null);
      updateVertexColors();
      showToast('Applied scanned skin tone.');
    } else {
      showToast('Start webcam or scan a photo first to sample skin tone.');
    }
  });

  el.btnResetCamera.addEventListener('click', () => {
    camera.position.set(0, 0.305, 0.68);
    controls.target.set(0, 0.285, 0.025);
    controls.update();
  });
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
async function main() {
  initThreeScene();
  buildDynamicControls();
  bindEvents();

  try {
    solver = await loadGNMModel((frac, label) => {
      el.loadingFill.style.width = `${Math.round(frac * 100)}%`;
      el.loadingSub.textContent = label;
    });

    baseIdentity = new Float32Array(solver.numIdentity);
    targetNewIdentity = solver.generateNewIdentity(null, 0.9);
    sculptOffsets = new Float32Array(solver.numIdentity);
    displayIdentity = new Float32Array(targetNewIdentity);
    desiredIdScratch = new Float32Array(solver.numIdentity);
    targetExpression = new Float32Array(solver.numExpression);
    smoothedExpression = new Float32Array(solver.numExpression);

    buildGNMMeshes();
    setMorphValue(100);
    setStatus('Studio ready');
    el.loadingOverlay.classList.add('done');

    requestAnimationFrame(animate);
  } catch (err) {
    console.error('Failed to initialize GNM-v4:', err);
    el.loadingSub.textContent = `Error: ${err.message}`;
    setStatus('Load failed');
  }
}

main();
