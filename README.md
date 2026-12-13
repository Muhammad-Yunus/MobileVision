<div align="center">
  <img src="docs/logo.png" alt="Mobile Vision Mascot" width="120" height="120" />
  <h1>Mobile Vision</h1>
  <p><strong>On-device real-time &amp; static computer vision engine for Android — powered by CameraX, Jetpack Compose, and ONNX Runtime Mobile.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Kotlin-2.4-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin" />
    <img src="https://img.shields.io/badge/Jetpack%20Compose-M3-4285F4?style=for-the-badge&logo=jetpackcompose&logoColor=white" alt="Jetpack Compose" />
    <img src="https://img.shields.io/badge/CameraX-1.5.0-34D399?style=for-the-badge&logo=android&logoColor=white" alt="CameraX" />
    <img src="https://img.shields.io/badge/ONNX%20Runtime-1.24.3-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/Min%20SDK-24%20(Android%207.0)-64748B?style=flat-square" alt="Min SDK 24" />
    <img src="https://img.shields.io/badge/Target%20SDK-36-64748B?style=flat-square" alt="Target SDK 36" />
    <img src="https://img.shields.io/badge/Inference-100%25%20On--Device-10B981?style=flat-square" alt="Offline Inference" />
    <img src="https://img.shields.io/badge/Accelerator-NNAPI%20FP16%20%7C%20XNNPACK%20%7C%20QNN-38BDF8?style=flat-square" alt="Accelerators" />
  </p>
</div>

---

## Overview

**Mobile Vision** executes local computer vision pipelines directly on Android hardware without cloud round-trips. Load any compatible `.onnx` model alongside optional `.json` manifests or `.txt` label lists, hot-swap models at runtime without restarting the camera session, and visualize bounding boxes, keypoints, object trajectories, face embeddings, crossing counters, and dwell-time zones in real time.

### Highlights
- **Hardware-Accelerated ONNX Inference** — Powered by **ONNX Runtime Mobile `1.24.3`** with `Auto (Best EP)`, **Android NNAPI (`NNAPIFlags.USE_FP16`)** for NPU/GPU delegation, **XNNPACK** (ARM NEON / KleidiAI SIMD) with `session.intra_op.allow_spinning = 0` & `session.dynamic_block_base = 4`, optional **Qualcomm QNN HTP** auto-detection, and cascading session fallbacks.
- **2-Stage Non-Blocking Inference Pipeline** — Decouples CameraX ingress (`SurfaceView` `PERFORMANCE` mode + `< 1 ms` raw RGBA plane copy into a 6-slot `RawCameraFrame` pool) from dedicated **Preprocess (`mv-preprocess`)** and **ORT Inference (`mv-ort-infer`)** workers using triple-buffered native direct tensors so preprocessing never stalls ORT or CameraX.
- **Zero-Bitmap Fused LUT Preprocessing & Cache-Friendly Decoding** — Directly packs rotated, mirrored, letterboxed `RawCameraFrame` bytes into NCHW/NHWC `FloatBuffer`/`ShortBuffer` (`FLOAT16`)/`ByteBuffer` via precomputed 256-entry normalization LUTs and sequential channel-major YOLO output scanning (`ThreadLocal` buffers, zero per-frame `Bitmap` allocations).
- **Draw-Phase Native Canvas Rendering** — `VisionOverlayCanvas` isolates live telemetry updates (`StateFlow<VisionOverlayState>`) into the Compose draw phase and renders via `android.graphics.Canvas` with cached `Paint`, `Path`, and `RectF` instances — eliminating per-frame `TextMeasurer` allocations and screen recomposition.
- **Static Image Inference** — Zero-permission Android Photo Picker (`PickVisualMedia`) with EXIF orientation decoding through the exact same ONNX pipeline.
- **Dynamic ONNX Loader & Runtime Hot-Swap** — SAF document import (`OpenDocument`), embedded Ultralytics `names`/`task` metadata extraction, automatic input/output tensor shape & `FP32`/`FP16`/`UINT8` I/O support, and thread-safe session swapping.
- **Multi-Task Output Decoders** — Supports YOLOv5/v8/v11, NMS-exported `[1, N, 6]`/`[1, N, 7]`, SSD/UltraFace multi-tensor, COCO 17-keypoint Pose, Image Classification softmax, and Face Recognition L2-normalized cosine matching.
- **Spatial Analytics & Tracking** — IoU + centroid multi-object tracking with motion trails, directed `IN`/`OUT` line crossing, and interactive draggable `Zone A` polygon occupancy + dwell-time calculation.

---

## Screenshots

<table>
  <tr>
    <td align="center" width="33.3%">
      <img src="docs/screen_home.jpg" alt="Home Workspace with Mascot and Quick Menu Cards" /><br />
      <sub><b>01 | Home Workspace</b></sub>
    </td>
    <td align="center" width="33.3%">
      <img src="docs/screen_models.jpg" alt="Load Model and Input Source" /><br />
      <sub><b>02 | Load Model &amp; Input</b></sub>
    </td>
    <td align="center" width="33.3%">
      <img src="docs/screen_detection.jpg" alt="Real-time Object Detection" /><br />
      <sub><b>03 | Object Detection</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="33.3%">
      <img src="docs/screen_face_tracking.jpg" alt="Face Recognition and Object Tracking" /><br />
      <sub><b>04 | Face &amp; Tracking</b></sub>
    </td>
    <td align="center" width="33.3%">
      <img src="docs/screen_analytics.jpg" alt="Line Crossing and Zone Analytics" /><br />
      <sub><b>05 | Counting &amp; Zones</b></sub>
    </td>
    <td align="center" width="33.3%">
      <img src="docs/screen_settings.jpg" alt="Runtime and Engine Settings" /><br />
      <sub><b>06 | Engine Settings</b></sub>
    </td>
  </tr>
</table>

---

## Project Structure

```text
Mobile Vision/
├── .github/workflows/
│   └── android-ci.yml                        # GitHub Actions CI/CD (test, debug/release APK & AAB)
├── app/
│   ├── build.gradle.kts                      # Module config, signingConfigs, dependencies
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml           # CAMERA permission & MainActivity config
│       │   ├── java/com/example/
│       │   │   ├── MainActivity.kt           # Edge-to-edge host, type-safe NavHost, floating glass nav
│       │   │   ├── camera/
│       │   │   │   ├── CameraFrameProcessor.kt   # Drop-oldest CameraX ImageAnalysis analyzer
│       │   │   │   ├── CameraPreviewViewport.kt  # Lifecycle-bound PreviewView + ImageAnalysis
│       │   │   │   └── ImageDecoderUtil.kt       # EXIF-aware gallery bitmap decoder
│       │   │   ├── data/
│       │   │   │   ├── ModelRepository.kt        # .onnx / .json / .txt loader & Face Gallery store
│       │   │   │   └── SettingsRepository.kt     # DataStore preferences (provider, threads, thresholds)
│       │   │   ├── engine/
│       │   │   │   ├── OnnxEngineManager.kt      # Thread-safe OrtEnvironment, OrtSession & hot-swap
│       │   │   │   ├── TensorPreprocessor.kt     # Letterbox resize & NCHW/NHWC float tensor builder
│       │   │   │   ├── TaskOutputDecoders.kt     # YOLO, SSD, UltraFace, Pose, Classification, Face decoders
│       │   │   │   └── VisionTrackerAndAnalytics.kt # IoU/centroid tracker, line crossing, zone dwell
│       │   │   ├── model/
│       │   │   │   └── VisionModels.kt           # Immutable domain & UI state models
│       │   │   └── ui/
│       │   │       ├── VisionViewModel.kt        # StateFlow orchestration & inference executor
│       │   │       ├── components/
│       │   │       │   ├── VisionCommonComponents.kt # Frosted slate-glass surfaces, backdrop & nav bar
│       │   │       │   └── VisionOverlayCanvas.kt    # Coordinate-mapped CV overlay & draggable zone
│       │   │       ├── screens/
│       │   │       │   ├── HomeScreen.kt             # 01 | Mascot hero card & workspace quick-access grid
│       │   │       │   ├── ModelsScreen.kt           # 02 | Model loader, hot-swap & input chooser
│       │   │       │   ├── CameraVisionScreen.kt     # 03/04 | Live/static vision HUD & Face Enrollment
│       │   │       │   ├── AnalyticsScreen.kt        # 05 | Static count, crossing line & Zone A
│       │   │       │   └── SettingsScreen.kt         # 06 | Accelerator, threads, thresholds & guide
│       │   │       └── theme/
│       │   │           ├── Color.kt, Theme.kt, Type.kt
│       │   └── res/
│       │       ├── drawable/                 # Adaptive icon assets, logo & img_home_mascot.png
│       │       ├── font/                     # Bundled Inter & JetBrains Mono TTFs
│       │       ├── mipmap-*/                 # Adaptive launcher icon assets
│       │       └── values/                   # strings.xml, colors.xml, themes.xml
│       └── test/java/com/example/
│           ├── VisionPipelineUnitTest.kt     # Letterbox, NMS, tracker, crossing & ray-casting tests
│           ├── ExampleRobolectricTest.kt
│           └── ExampleUnitTest.kt
├── docs/                                     # README logo & app screenshots
├── gradle/libs.versions.toml                 # Centralized Version Catalog
├── .gitignore                                # Excludes build artifacts, secrets & public/assets/aistudio/
├── build.gradle.kts                          # Root Gradle configuration
├── README.md                                 # Project documentation
└── settings.gradle.kts                       # Root project settings
```

---

## App System Architecture

Mobile Vision follows a **unidirectional MVVM + 2-stage non-blocking Producer-Consumer pipeline**, isolating CameraX ingress, fused tensor preprocessing, ONNX Runtime inference, and Draw-phase native `Canvas` rendering onto separate execution stages with zero per-frame `Bitmap` generation.

```mermaid
flowchart LR
    subgraph Input["1. Non-Blocking Input Stage"]
        CAM["CameraX SurfaceView (PERFORMANCE)<br/>&lt;1ms RawCameraFrame Copy (6-Slot Pool)"]
        GAL["Photo Picker (PickVisualMedia)<br/>+ ExifInterface Decoder"]
    end

    subgraph Engine["2. Pipelined 2-Stage ONNX Engine"]
        PREP["Stage 1 (mv-preprocess)<br/>Fused LUT Raw→Tensor • 3-Slot DirectBuffers"]
        ORT["Stage 2 (mv-ort-infer • ORT 1.24.3)<br/>NNAPI FP16 + XNNPACK SIMD / QNN<br/>Spin-Lock Off • Atomic Hot-Swap Lock"]
        DEC["TaskOutputDecoders<br/>Sequential L1-Cache Scan • ThreadLocal Buffers"]
        TRK["VisionTrackerAndAnalytics<br/>IoU Tracker • Line Cross • Zone Dwell"]
    end

    subgraph Storage["3. Local Persistence"]
        REPO["ModelRepository<br/>.onnx / .json / .txt + Face Gallery"]
        DS["SettingsRepository<br/>Jetpack DataStore"]
    end

    subgraph UI["4. Zero-Recomposition Presentation"]
        VM["VisionViewModel<br/>StateFlow&lt;VisionOverlayState&gt; + uiState"]
        HUD["5-Tab Frosted Slate-Glass UI<br/>Leaf-Isolated Live Badges"]
        CANVAS["VisionOverlayCanvas<br/>Draw-Phase Native Canvas + Cached Paints"]
    end

    CAM --> VM
    GAL --> VM
    VM --> PREP --> ORT --> DEC --> TRK --> VM
    REPO <--> VM
    DS <--> VM
    VM --> HUD
    VM --> CANVAS
```

### Hardware Acceleration & Performance Engineering
1. **Tiered Hardware Acceleration (`OnnxEngineManager`)** — `Auto (Best EP)` probes `OrtEnvironment.getAvailableProviders()` at runtime and configures `OrtSession.SessionOptions` in priority order: Qualcomm `QNN HTP` → `NNAPI (NNAPIFlags.USE_FP16)` + `XNNPACK` hybrid fallback → `XNNPACK` SIMD (`intra_op_num_threads`) → `Standard CPU`. If an OEM NNAPI HAL rejects a graph op during `createSession()`, the loader automatically cascades to `XNNPACK` without crashing.
2. **Thread Contention & Thermal Elimination** — When `XNNPACK` owns compute threads, ONNX Runtime configures `session.intra_op.allow_spinning = "0"`, `setIntraOpNumThreads(1)`, `setInterOpNumThreads(1)`, `ExecutionMode.SEQUENTIAL`, `setMemoryPatternOptimization(true)`, `session.dynamic_block_base = "4"`, and `session.set_denormal_as_zero = "1"`.
3. **2-Stage Pipelined Non-Blocking Execution** — `CameraPreviewViewport` copies RGBA plane bytes into a pooled `RawCameraFrame` in `< 1 ms` and closes `ImageProxy` immediately. Stage 1 (`mv-preprocess`) builds the next tensor in a triple-buffered native `DirectBuffer` while Stage 2 (`mv-ort-infer`) executes `session.run()` concurrently on the previous buffer.
4. **Zero-Bitmap Fused LUT Preprocessing & Cache-Friendly Decoding** — `TensorPreprocessor` fuses rotation (`0°`/`90°`/`180°`/`270°`), front-camera mirroring, letterbox scaling, and 256-entry normalization LUT lookups directly from raw camera bytes, while `TaskOutputDecoders` scans `[class][anchor]` sequentially in `ThreadLocal` buffers to avoid L1 cache thrashing.
5. **Draw-Phase Native Canvas Isolation** — `VisionOverlayCanvas` reads `State<VisionOverlayState>` strictly inside `Canvas { ... }` and renders boxes, trajectories, keypoints, and pill labels directly via `android.graphics.Canvas` with cached `Paint`/`Path`/`RectF` objects, avoiding Compose recompositions and `TextMeasurer` allocations on every frame.

---

## Tech Stack

| Layer | Technology / Library | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Kotlin | `2.4.21` | Primary application & CV logic |
| **UI Framework** | Jetpack Compose + Material 3 | BOM `2024.09.00` | Declarative frosted slate-glass UI & custom `Canvas` |
| **Navigation** | Navigation Compose + Kotlin Serialization | `2.8.9` / `1.8.1` | Type-safe `@Serializable` 5-tab routing |
| **Camera** | AndroidX CameraX (`core`, `camera2`, `lifecycle`, `view`) | `1.5.0` | Lifecycle-bound preview & `ImageAnalysis` frame stream |
| **ML Inference** | ONNX Runtime Android (`onnxruntime-android`) | `1.24.3` | On-device `.onnx` execution (`NNAPI FP16`, `XNNPACK SIMD`, `QNN`, `CPU`) |
| **Image Loading** | Coil Compose | `2.7.0` | Local enrolled face avatar rendering |
| **Persistence** | Jetpack DataStore Preferences + File Storage | `1.1.7` | Runtime settings, recent models, manifests & face embeddings |
| **Concurrency** | Kotlin Coroutines & `StateFlow` | `1.10.2` | Lifecycle-aware state & async I/O |
| **Typography** | Inter & JetBrains Mono (`.ttf`) | Bundled | Clean UI typography + tabular monospace CV metrics |
| **Testing** | JUnit 4, Coroutines Test, Robolectric | `4.13.2` / `4.16.1` | Geometry, NMS, tracker, crossing & zone unit tests |

---

## How to Build

### Prerequisites
- **Android Studio** Ladybug / Meerkat or newer (JDK 11+, Android SDK 36).
- An Android device or emulator running **Android 7.0 (API 24)+** (physical device recommended for CameraX & NNAPI benchmarking).

### 1. Prepare Local `.onnx` Models (Optional Pre-Bundling)
You can import `.onnx` models directly at runtime via **Models → Import .onnx** (including standard Ultralytics exports such as `YOLO("yolo11n.pt").export(format="onnx", imgsz=640)`—if NNAPI rejects YOLO11 `Split` ops on a device, the engine automatically falls back to `XNNPACK SIMD`), or bundle them into the APK before building:
1. Place `.onnx` files (plus optional `<model_name>.json` manifest or `<model_name>.txt` labels) inside `app/src/main/assets/models/`.
2. Sample manifest format:
   ```json
   {
     "name": "yolov8n_det.onnx",
     "task": "object_detection",
     "precision": "FP32",
     "decoder": "yolo_v8",
     "inputWidth": 640,
     "inputHeight": 640,
     "layout": "NCHW",
     "labels": ["person", "bicycle", "car"]
   }
   ```

### 2. Build & Run Unit Tests via Gradle
```bash
# Build Debug APK
./gradlew :app:assembleDebug

# Run core CV pipeline unit tests (letterbox, NMS, tracker, line crossing, polygon zone)
./gradlew :app:testDebugUnitTest --tests "com.example.VisionPipelineUnitTest" --tests "com.example.ExampleUnitTest"
```

---

## How to Deploy

### Option A — Deploy Debug Build to a Connected Android Device (ADB)
```bash
./gradlew :app:installDebug
adb shell am start -n com.aistudio.mobilevision.vxrkmn/com.example.MainActivity
```

### Option B — Build Signed Release APK / Android App Bundle (AAB)
Set your upload keystore environment variables and build the release artifacts:
```bash
export KEYSTORE_PATH="/path/to/my-upload-key.jks"
export STORE_PASSWORD="your_store_password"
export KEY_PASSWORD="your_key_password"

# Generate Release APK
./gradlew :app:assembleRelease

# Generate Google Play App Bundle (.aab)
./gradlew :app:bundleRelease
```
Outputs are generated under:
- `app/build/outputs/apk/release/`
- `app/build/outputs/bundle/release/`

### Option C — Automated GitHub Actions CI/CD
The workflow at `.github/workflows/android-ci.yml` automatically runs unit tests, builds and signs (`v1`/`v2`/`v3`) the Debug APK on pull requests and pushes, builds signed Release APK + AAB on `main`/`master` or `workflow_dispatch`, and publishes a GitHub Release when pushing `v*` tags.
Configure these optional repository secrets for consistent release signing:
- `RELEASE_KEYSTORE_BASE64` (base64-encoded `.jks` keystore with alias `upload`)
- `STORE_PASSWORD`
- `KEY_PASSWORD`

### Option D — Push `.onnx` Models via ADB for Testing
Once installed, you can also push `.onnx` models and manifests directly to the app's private models directory or import them from Downloads using the in-app SAF picker (**Models → Hot-Swap Model → Load .onnx File from Device**).
