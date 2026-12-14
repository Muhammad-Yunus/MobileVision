<div align="center">
  <img src="docs/logo.png" alt="Mobile Vision Mascot" width="120" height="120" />
  <h1>Mobile Vision</h1>
  <p><strong>Dual-engine real-time &amp; static computer vision runtime for Android — powered by CameraX, Jetpack Compose, LiteRT 2.3.0 (GPU/NPU/NEON), and ONNX Runtime Mobile 1.24.3.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Kotlin-2.4-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin" />
    <img src="https://img.shields.io/badge/Jetpack%20Compose-M3-4285F4?style=for-the-badge&logo=jetpackcompose&logoColor=white" alt="Jetpack Compose" />
    <img src="https://img.shields.io/badge/LiteRT-2.3.0%20GPU%2FNPU-34D399?style=for-the-badge&logo=tensorflow&logoColor=white" alt="LiteRT 2.3.0" />
    <img src="https://img.shields.io/badge/ONNX%20Runtime-1.24.3-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/Min%20SDK-24%20(Android%207.0)-64748B?style=flat-square" alt="Min SDK 24" />
    <img src="https://img.shields.io/badge/Target%20SDK-36-64748B?style=flat-square" alt="Target SDK 36" />
    <img src="https://img.shields.io/badge/Inference-100%25%20On--Device-10B981?style=flat-square" alt="Offline Inference" />
    <img src="https://img.shields.io/badge/Accelerator-OpenCL%20GPU%20FP16%20%7C%20NPU%20INT8%20%7C%20NEON%20SIMD-38BDF8?style=flat-square" alt="Accelerators" />
  </p>
  <p>
    <a href="https://colab.research.google.com/github/Muhammad-Yunus/MobileVision/blob/main/tools/Mobile_Vision_Model_Converter.ipynb" target="_blank" rel="noopener noreferrer">
      <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab — Model Conversion" />
    </a>
  </p>
</div>

---

## Overview

**Mobile Vision** executes local computer vision pipelines directly on Android hardware without cloud round-trips. Load any **`.tflite` (LiteRT)** or **`.onnx` (ONNX Runtime)** model alongside optional `.json` manifests or `.txt` label lists, hot-swap models at runtime without restarting the camera session, and visualize bounding boxes, keypoints, object trajectories, face embeddings, crossing counters, and dwell-time zones in real time.

### Highlights
- **Dual-Engine Hardware Acceleration (`VisionEngineManager`)**
  - **LiteRT `2.3.0` (`CompiledModel`)** for `.tflite` / `.lite` models — unlocks true **OpenCL / OpenGL GPU FP16 Delegation** (`litert-gpu` with shader program caching in `codeCacheDir`), **Android Hardware NPU / INT8**, and **XNNPACK ARM NEON SIMD** (`xnnPackFlags = 0x23` + weight cache).
  - **ONNX Runtime Mobile `1.24.3`** for `.onnx` models — multi-threaded **XNNPACK** (`intra_op` thread pool with `allow_spinning = 0`), **NNAPI FP16** + cascading fallback, and **Qualcomm QNN HTP** auto-detection.
- **Model Conversion, Pruning & Quantization Pipeline (`tools/convert_model.py`)** — One-command Python pipeline (paired with an in-app **Convert & Optimize Studio** command builder) to prune `.pt` weights (Structured L2 / Unstructured L1 + BatchNorm recalibration), quantize to **GPU FP16**, **Full-INT8 NPU**, or **ONNX QDQ INT8**, and emit ready-to-import `<model>.tflite`/`.onnx` + `<model>.json` + `<model>.txt`.
- **2-Stage Non-Blocking Inference Pipeline** — Decouples CameraX ingress (`SurfaceView` `PERFORMANCE` mode + `< 1 ms` raw RGBA plane copy into a 6-slot `RawCameraFrame` pool) from dedicated **Preprocess (`mv-preprocess`)** and **Inference (`mv-engine-infer`)** workers using triple-buffered native direct tensors and per-stage latency telemetry (`Prep`, `Infer`, `Dec` ms).
- **Zero-Bitmap Fused LUT Preprocessing (FP32 / FP16 / INT8 / UINT8)** — Directly packs rotated, mirrored, letterboxed `RawCameraFrame` bytes into NCHW/NHWC `FloatBuffer`/`ShortBuffer` (`FLOAT16`)/`ByteBuffer` (affine quantized `INT8`/`UINT8` via 256-entry LUTs) with zero per-frame `Bitmap` allocations.
- **Pure-Kotlin FlatBuffer & ONNX Graph Inspector** — `TfliteFlatBufferInspector` reads `.tflite` (`TFL3`) input/output shapes, data types, quantization (`scale`, `zero_point`), and embedded metadata labels without loading a secondary runtime.
- **Draw-Phase Native Canvas Rendering** — `VisionOverlayCanvas` isolates live telemetry updates (`StateFlow<VisionOverlayState>`) into the Compose draw phase and renders via `android.graphics.Canvas` with cached `Paint`, `Path`, and `RectF` instances.
- **Multi-Task Output Decoders & Spatial Analytics** — Supports YOLOv5/v8/v11 (both pixel `.onnx` and normalized `[0..1]` `.tflite` coords, plus INT8/UINT8 affine dequantization), NMS-exported tensors, UltraFace, COCO 17-keypoint Pose, Classification, Face Recognition cosine matching, IoU tracking, `IN`/`OUT` line crossing, and Zone A dwell analytics.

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
├── tools/
│   ├── Mobile_Vision_Model_Converter.ipynb    # Interactive Google Colab converter (install, upload, prune, export & download .tflite)
│   ├── convert_model.py                      # .pt/.onnx -> LiteRT GPU FP16 / NPU INT8 / ONNX INT8 + Pruning CLI
│   └── requirements.txt                      # Python conversion & quantization dependencies
├── app/
│   ├── build.gradle.kts                      # Module config, signingConfigs, LiteRT + ORT dependencies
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
│       │   │   │   ├── ModelRepository.kt        # .tflite / .onnx / .json / .txt loader & Face Gallery
│       │   │   │   └── SettingsRepository.kt     # DataStore preferences (accelerator, threads, thresholds)
│       │   │   ├── engine/
│       │   │   │   ├── VisionEngineManager.kt    # Dual-engine coordinator (.tflite -> LiteRT, .onnx -> ORT)
│       │   │   │   ├── LiteRtEngineManager.kt    # LiteRT 2.3.0 CompiledModel (GPU FP16, NPU, XNNPACK)
│       │   │   │   ├── TfliteFlatBufferInspector.kt # Pure-Kotlin TFL3 tensor, quant & label inspector
│       │   │   │   ├── OnnxEngineManager.kt      # Thread-safe OrtEnvironment, OrtSession & hot-swap
│       │   │   │   ├── TensorPreprocessor.kt     # Letterbox, rotation & FP32/FP16/INT8 LUT tensor builder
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
│       │   │       │   ├── ModelsScreen.kt           # 02 | Model loader, hot-swap & Convert Studio sheet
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
│           ├── VisionPipelineUnitTest.kt     # Letterbox, FlatBuffer, INT8 quant, NMS, tracker tests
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

Mobile Vision follows a **unidirectional MVVM + 2-stage non-blocking Producer-Consumer pipeline**, isolating CameraX ingress, fused tensor preprocessing, dual-engine LiteRT / ONNX Runtime inference, and Draw-phase native `Canvas` rendering onto separate execution stages with zero per-frame `Bitmap` generation.

```mermaid
flowchart LR
    subgraph Input["1. Non-Blocking Input Stage"]
        CAM["CameraX SurfaceView (PERFORMANCE)<br/>&lt;1ms RawCameraFrame Copy (6-Slot Pool)"]
        GAL["Photo Picker (PickVisualMedia)<br/>+ ExifInterface Decoder"]
    end

    subgraph Engine["2. Pipelined Dual-Engine Runtime"]
        PREP["Stage 1 (mv-preprocess)<br/>Fused LUT Raw→Tensor (FP32/FP16/INT8)<br/>3-Slot DirectBuffers"]
        LRT["LiteRT 2.3.0 (.tflite)<br/>OpenCL GPU FP16 / NPU / XNNPACK"]
        ORT["ONNX Runtime 1.24.3 (.onnx)<br/>XNNPACK Multi-Thread / NNAPI / QNN"]
        DEC["TaskOutputDecoders<br/>INT8 Dequant • Sequential Scan"]
        TRK["VisionTrackerAndAnalytics<br/>IoU Tracker • Line Cross • Zone Dwell"]
    end

    subgraph Storage["3. Local Persistence"]
        REPO["ModelRepository<br/>.tflite / .onnx / .json / .txt + Faces"]
        DS["SettingsRepository<br/>Jetpack DataStore"]
    end

    subgraph UI["4. Zero-Recomposition Presentation"]
        VM["VisionViewModel<br/>StateFlow&lt;VisionOverlayState&gt; + uiState"]
        HUD["5-Tab Frosted Slate-Glass UI<br/>Stage Telemetry + Convert Studio"]
        CANVAS["VisionOverlayCanvas<br/>Draw-Phase Native Canvas + Cached Paints"]
    end

    CAM --> VM
    GAL --> VM
    VM --> PREP --> LRT --> DEC --> TRK --> VM
    PREP --> ORT --> DEC
    REPO <--> VM
    DS <--> VM
    VM --> HUD
    VM --> CANVAS
```

### Why Dual-Engine? Hardware Acceleration & Optimization Engineering
Standard `onnxruntime-android` does not ship an OpenCL/Vulkan GPU Execution Provider on Android, and Android NNAPI frequently rejects YOLO11 `Split` ops (`AddNnapiSplit`), silently falling back to CPU (`3–4 FPS` at `640×640 FP32`). Mobile Vision solves this on both fronts:

1. **LiteRT `2.3.0` (`LiteRtEngineManager`) for GPU & NPU**:
   - Uses `CompiledModel.create(filePath, Options(Accelerator.GPU))` with `GpuOptions(precision = FP16, priority = HIGH, serializeProgramCache = true)` so Adreno / Mali / Immortalis GPUs execute YOLO backbones in **OpenCL/OpenGL FP16**.
   - Supports `Accelerator.NPU` for INT8 quantized models and `Accelerator.CPU` with `CpuOptions(numThreads, xnnPackFlags = 0x23, xnnPackWeightCachePath)` for **ARM NEON SIMD** with persistent XNNPACK weight packing.
   - Enforces strict single-thread executor confinement (`mv-engine-infer`) across model creation, `run()`, and `close()` as required by LiteRT `CompiledModel`.
2. **ONNX Runtime `1.24.3` Thread-Pool Fix (`OnnxEngineManager`)**:
   - Configures multi-threaded `setIntraOpNumThreads(threads)` even under XNNPACK so non-XNNPACK ops (`SiLU`, `Split`, `Resize`, `Concat`) run across worker cores instead of bottlenecking on 1 thread, while keeping `session.intra_op.allow_spinning = "0"`.
3. **2-Stage Pipelined Zero-Copy Execution & Stage Telemetry**:
   - `CameraPreviewViewport` copies RGBA plane bytes into a pooled `RawCameraFrame` in `< 1 ms` and closes `ImageProxy` immediately. Stage 1 (`mv-preprocess`) populates triple-buffered direct buffers while Stage 2 (`mv-engine-infer`) runs inference concurrently, reporting `Prep`, `Infer`, and `Dec` latency individually.

---

## Model Conversion, Pruning & Quantization Pipeline (`tools/convert_model.py`)

<p>
  <a href="https://colab.research.google.com/github/Muhammad-Yunus/MobileVision/blob/main/tools/Mobile_Vision_Model_Converter.ipynb" target="_blank" rel="noopener noreferrer">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab — Model Conversion" />
  </a>
</p>

> **Google Colab Note:** Klik badge **Open In Colab** di atas untuk langsung membuka [`tools/Mobile_Vision_Model_Converter.ipynb`](tools/Mobile_Vision_Model_Converter.ipynb) dari repository `Muhammad-Yunus/MobileVision`, meng-install `tools/requirements.txt`, mengunggah model `.pt`/`.onnx`, menjalankan `tools/convert_model.py`, dan mengunduh `.tflite` + `.json` + `.txt`. Untuk konversi *zero-shot* tanpa *re-training* dataset, gunakan `PRUNE_RATIO = 0.0` (pruning pada model Nano seperti `yolo11n` memerlukan *fine-tuning* agar akurasi tidak turun).

To achieve **15–30+ FPS** with YOLO11n/YOLOv8n on mobile devices, run the Colab notebook above or use the bundled converter CLI (or copy a preset command directly from the **Models → Convert & Optimize Studio** sheet in the app):

```bash
pip install -r tools/requirements.txt

# 1. Fastest GPU Path (Lossless): LiteRT FP16 + 416x416 input
python tools/convert_model.py \
  --input yolo11n.pt \
  --target litert_gpu_fp16 \
  --imgsz 416

# 2. Maximum NPU / NEON Path: Full-INT8 Calibrated LiteRT (use --finetune-epochs if pruning > 0)
python tools/convert_model.py \
  --input yolo11n.pt \
  --target litert_npu_int8 \
  --imgsz 416 \
  --calib-dir ./calib_images

# 3. ONNX Runtime INT8 Path (convert existing .onnx directly)
python tools/convert_model.py \
  --input yolo11n.onnx \
  --target onnx_int8 \
  --imgsz 640 \
  --calib-dir ./calib_images
```

Every run automatically writes:
- `<name>_<target>_<imgsz>.tflite` (or `.onnx`)
- `<name>_<target>_<imgsz>.json` (`ModelManifest` with layout `NHWC`/`NCHW`, precision, and classes)
- `<name>_<target>_<imgsz>.txt` (newline-separated class labels)

---

## Tech Stack

| Layer | Technology / Library | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Kotlin | `2.4.21` | Primary application & CV logic |
| **UI Framework** | Jetpack Compose + Material 3 | BOM `2024.09.00` | Declarative frosted slate-glass UI & custom `Canvas` |
| **Navigation** | Navigation Compose + Kotlin Serialization | `2.8.9` / `1.8.1` | Type-safe `@Serializable` 5-tab routing |
| **Camera** | AndroidX CameraX (`core`, `camera2`, `lifecycle`, `view`) | `1.5.0` | Lifecycle-bound preview & `ImageAnalysis` frame stream |
| **ML Inference (LiteRT)** | Google AI Edge LiteRT (`litert`, `litert-gpu`) | `2.3.0` | On-device `.tflite` execution (`GPU FP16 OpenCL/OpenGL`, `NPU`, `XNNPACK`) |
| **ML Inference (ONNX)** | ONNX Runtime Android (`onnxruntime-android`) | `1.24.3` | On-device `.onnx` execution (`XNNPACK SIMD`, `NNAPI FP16`, `QNN`) |
| **Image Loading** | Coil Compose | `2.7.0` | Local enrolled face avatar rendering |
| **Persistence** | Jetpack DataStore Preferences + File Storage | `1.1.7` | Runtime settings, recent models, manifests & face embeddings |
| **Concurrency** | Kotlin Coroutines & `StateFlow` | `1.10.2` | Lifecycle-aware state & async I/O |
| **Typography** | Inter & JetBrains Mono (`.ttf`) | Bundled | Clean UI typography + tabular monospace CV metrics |
| **Testing** | JUnit 4, Coroutines Test, Robolectric | `4.13.2` / `4.16.1` | FlatBuffer, quantization, NMS, tracker, crossing & zone unit tests |

---

## How to Build

### Prerequisites
- **Android Studio** Ladybug / Meerkat or newer (JDK 11+, Android SDK 36).
- An Android device or emulator running **Android 7.0 (API 24)+** (physical device recommended for CameraX, LiteRT GPU OpenCL/OpenGL, and NPU benchmarking).

### 1. Prepare Local `.tflite` or `.onnx` Models (Optional Pre-Bundling)
You can import `.tflite` or `.onnx` models directly at runtime via **Models → Import Model**, or bundle them into the APK before building inside `app/src/main/assets/models/`.

### 2. Build & Run Unit Tests via Gradle
```bash
# Build Debug APK
./gradlew :app:assembleDebug

# Run core CV pipeline unit tests (letterbox, FlatBuffer, INT8, NMS, tracker, zone)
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
```bash
export KEYSTORE_PATH="/path/to/my-upload-key.jks"
export STORE_PASSWORD="your_store_password"
export KEY_PASSWORD="your_key_password"

./gradlew :app:assembleRelease
./gradlew :app:bundleRelease
```
Outputs are generated under `app/build/outputs/apk/release/` and `app/build/outputs/bundle/release/`.

### Option C — Automated GitHub Actions CI/CD
The workflow at `.github/workflows/android-ci.yml` automatically runs unit tests, builds and signs (`v1`/`v2`/`v3`) the Debug APK on pull requests and pushes, builds signed Release APK + AAB on `main`/`master` or `workflow_dispatch`, and publishes a GitHub Release when pushing `v*` tags.

### Option D — Push Converted Models to Device
Copy the generated `.tflite` (or `.onnx`) + `.json` + `.txt` files from `./converted_models/` onto your phone Downloads folder and tap **Models → Hot-Swap Model → Load .tflite / .onnx File from Device**.

