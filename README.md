# GNM-v4 Face Studio

A real-time, browser-based 3D face reconstruction, identity morphing, and expression studio powered by Google's **[GNM-v4](https://huggingface.co/google/gnm-v4)** (*Generative aNthropometric Model*) OpenXR head model, **Three.js**, and **MediaPipe Face Landmarker**.

## What It Does

- **Real-Time Webcam Tracking (60 FPS):** Tracks your face locally in the browser using MediaPipe Face Landmarker and maps 52 facial blendshapes, 3D head pose, and independent eye gaze onto GNM-v4's **68 OpenXR facial & tongue blendshapes** and **4 kinematic LBS joints** (`neck`, `head`, `left_eye`, `right_eye`).
- **Scan My Face → Build a New Face:** Captures 68 3D facial landmarks from your webcam (or an uploaded portrait photo), aligns them via 3D similarity Procrustes, solves a Ridge-regularized fit directly into GNM-v4's identity space, samples your natural skin tone, and lets you:
  - **Build a brand-new 3D face** in GNM-v4's statistical identity space
  - **Morph smoothly** between *Your Scanned Face (0%)*, *New Face (100%)*, *Anti-Face (-100%)*, and *Caricature (+175%)*
  - **Remix** (*Sibling Remix*, *Opposite Identity*), sculpt 8 anatomical dimensions, and save up to 4 face slots
- **Full Internal Head Anatomy:** Switch between *Natural Skin*, *Studio Clay*, *X-Ray Inner Head*, *Anatomical Map*, and *Wireframe* to inspect the **17,821-vertex** head mesh—including scleras, irises, pupils, glossy corneas, articulated upper & lower teeth, gums, and tongue.
- **3D Export:** Export your newly built 3D face anytime as a Wavefront **`.OBJ`** mesh.

## Run Locally

Requires **Node.js 22+** (or Bun). All 3D assets, Three.js, and MediaPipe Face Landmarker WASM/models are bundled directly in the repo—no external API keys or CDN downloads needed.

```bash
npm install
npm start
```

Then open **http://localhost:8080** in your browser and click **Start Webcam** (or **Photo** to upload a portrait image).

## Project Structure

```text
.
├── server.js                      # Express static server (serves pre-gzipped GNM-v4 weights & vendored deps)
├── package.json
└── public/
    ├── index.html                 # Studio UI
    ├── styles.css                 # Warm photographic studio styling
    ├── app.js                     # Three.js renderer, animation loop, webcam/photo controller
    ├── gnm-solver.js              # Pure-JS GNM-v4 sparse forward pass, LBS, 68-landmark Procrustes+Ridge fitter, OBJ exporter
    ├── mediapipe-bridge.js        # MediaPipe -> GNM-v4 OpenXR blendshape, pose, gaze & skin-tone mapper
    ├── gnm_v4_meta.json           # GNM-v4 OpenXR metadata & binary section offsets
    ├── gnm_v4_openxr.bin.gz       # Packed GNM-v4 OpenXR head basis (17,821 verts, 57 identity modes, 68 expressions, 68 landmarks)
    └── models/
        └── face_landmarker.task   # MediaPipe Face Landmarker float16 model
```

## Attribution & License

- Built on Google's **GNM-v4** (*Generative aNthropometric Model*, [github.com/google/GNM](https://github.com/google/GNM), [huggingface.co/google/gnm-v4](https://huggingface.co/google/gnm-v4)), licensed under the **Apache License 2.0**.
- Uses **MediaPipe Face Landmarker** (Apache 2.0) and **Three.js** (MIT).
