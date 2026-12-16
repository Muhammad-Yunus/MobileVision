package com.example

import com.example.data.SettingsRepository
import com.example.engine.LetterboxTransform
import com.example.engine.LiteRtEngineManager
import com.example.engine.RawFrameMappingHelper
import com.example.engine.TaskOutputDecoders
import com.example.engine.VisionTrackerAndAnalytics
import com.example.model.DetectionResult
import com.example.model.ExecutionProviderOption
import com.example.model.LineCrossingConfig
import com.example.model.LineDirectionMode
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.OnnxModelMetadata
import com.example.model.RuntimeSettings
import com.example.model.VisionTaskMode
import com.example.model.ZoneDirectionMode
import com.example.model.ZonePolygonConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionPipelineUnitTest {

    @Test
    fun letterboxTransform_mapsCoordinatesBackAccurately() {
        // 640x480 image letterboxed into 640x640 -> scale = 1.0, padX = 0, padY = 80
        val tf = LetterboxTransform(
            sourceWidth = 640,
            sourceHeight = 480,
            targetWidth = 640,
            targetHeight = 640,
            scale = 1.0f,
            padX = 0f,
            padY = 80f,
        )
        assertEquals(0.5f, tf.modelPixelToNormalizedX(320f), 0.001f)
        assertEquals(0.0f, tf.modelPixelToNormalizedY(80f), 0.001f)
        assertEquals(1.0f, tf.modelPixelToNormalizedY(560f), 0.001f)
        assertEquals(0.5f, tf.modelPixelToNormalizedY(320f), 0.001f)
    }

    @Test
    fun nms_suppressesOverlappingSameClassBoxes() {
        val boxA = DetectionResult(
            box = NormalizedBox(0.1f, 0.1f, 0.5f, 0.5f),
            label = "person",
            classId = 0,
            confidence = 0.92f,
        )
        val boxB = DetectionResult(
            box = NormalizedBox(0.12f, 0.12f, 0.51f, 0.51f),
            label = "person",
            classId = 0,
            confidence = 0.78f,
        )
        val boxC = DetectionResult(
            box = NormalizedBox(0.6f, 0.6f, 0.9f, 0.9f),
            label = "laptop",
            classId = 63,
            confidence = 0.88f,
        )
        val kept = TaskOutputDecoders.applyNms(listOf(boxA, boxB, boxC), iouThreshold = 0.45f)
        assertEquals(2, kept.size)
        assertEquals(0.92f, kept[0].confidence, 0.001f)
        assertEquals(0.88f, kept[1].confidence, 0.001f)
    }

    @Test
    fun tracker_assignsConsistentIdsAndCountsLineCrossingAndZoneOccupancy() {
        val tracker = VisionTrackerAndAnalytics()
        val line = LineCrossingConfig(
            start = NormalizedPoint(0.1f, 0.5f),
            end = NormalizedPoint(0.9f, 0.5f),
        )
        val zone = ZonePolygonConfig(
            vertices = listOf(
                NormalizedPoint(0.2f, 0.6f),
                NormalizedPoint(0.8f, 0.6f),
                NormalizedPoint(0.8f, 0.9f),
                NormalizedPoint(0.2f, 0.9f),
            ),
        )

        // Frame 1: object above line (y = 0.35..0.45)
        val f1 = listOf(
            DetectionResult(NormalizedBox(0.4f, 0.35f, 0.6f, 0.45f), "person", 0, 0.95f)
        )
        val (d1, a1) = tracker.processFrame(f1, line, zone, nowMs = 1000L, enableTracking = true)
        val trackId = d1.first().trackId
        assertTrue(trackId != null)
        assertEquals(0, a1.totalLineCross)
        assertEquals(0, a1.zoneOccupancy)

        // Frame 2: object crosses line and enters Zone A (y = 0.62..0.78)
        val f2 = listOf(
            DetectionResult(NormalizedBox(0.4f, 0.62f, 0.6f, 0.78f), "person", 0, 0.94f)
        )
        val (d2, a2) = tracker.processFrame(f2, line, zone, nowMs = 4000L, enableTracking = true)
        assertEquals(trackId, d2.first().trackId)
        assertTrue(d2.first().inZone)
        assertEquals(1, a2.totalLineCross)
        assertEquals(1, a2.zoneOccupancy)

        // Frame 3: stays in zone for 3 more seconds -> dwell = 3s
        val (d3, a3) = tracker.processFrame(f2, line, zone, nowMs = 7000L, enableTracking = true)
        assertTrue(d3.first().inZone)
        assertEquals(3, a3.zoneDwellAvgSec)
    }

    @Test
    fun polygonRayCasting_correctlyDistinguishesInsideAndOutside() {
        val poly = listOf(
            NormalizedPoint(0.2f, 0.2f),
            NormalizedPoint(0.8f, 0.2f),
            NormalizedPoint(0.8f, 0.8f),
            NormalizedPoint(0.2f, 0.8f),
        )
        assertTrue(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.5f, 0.5f), poly))
        assertFalse(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.1f, 0.5f), poly))
        assertFalse(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.9f, 0.9f), poly))
    }

    @Test
    fun yolo11Transposed_decodesThreeClassPillModelAccurately() {
        val numAnchors = 100
        val channels = 7 // 4 bbox + 3 classes (pill, capsule, tablet)
        val data = FloatArray(channels * numAnchors)
        // Anchor 42: pixel coords cx=320, cy=320, w=120, h=80, class 1 ('capsule') = 0.89
        val a = 42
        data[0 * numAnchors + a] = 320f
        data[1 * numAnchors + a] = 320f
        data[2 * numAnchors + a] = 120f
        data[3 * numAnchors + a] = 80f
        data[4 * numAnchors + a] = 0.05f
        data[5 * numAnchors + a] = 0.89f
        data[6 * numAnchors + a] = 0.03f

        val meta = OnnxModelMetadata(
            id = "yolo11n",
            fileName = "yolo11n.onnx",
            filePath = "/tmp/yolo11n.onnx",
            precisionLabel = "FP32",
            taskMode = VisionTaskMode.OBJECT_DETECTION,
            inputTensorName = "images",
            inputTensorShapeText = "1x3x640x640 NCHW",
            inputWidth = 640,
            inputHeight = 640,
            isNchw = true,
            isFloatInput = true,
            bgrOrder = false,
            normalizeMean = floatArrayOf(0f, 0f, 0f),
            normalizeStd = floatArrayOf(255f, 255f, 255f),
            decoderHint = "auto",
            acceleratorLabel = "CPU (XNNPACK)",
            manifestValid = true,
            manifestStatusText = "ONNX Metadata (3 classes)",
            labels = listOf("pill", "capsule", "tablet"),
            fileSizeBytes = 1024L,
            inputSpecs = emptyList(),
            outputSpecs = emptyList(),
            summarySubtext = "Object Detection, 3 classes",
        )
        val tf = LetterboxTransform(640, 640, 640, 640, 1f, 0f, 0f)
        val out = TaskOutputDecoders.decode(
            tensors = listOf(TaskOutputDecoders.RawTensor("output0", longArrayOf(1L, 7L, numAnchors.toLong()), data)),
            metadata = meta,
            activeTask = VisionTaskMode.OBJECT_DETECTION,
            transform = tf,
            confThreshold = 0.50f,
            iouThreshold = 0.45f,
            enrolledFaces = emptyList(),
        )
        assertEquals(1, out.detections.size)
        assertEquals("capsule", out.detections.first().label)
        assertEquals(0.89f, out.detections.first().confidence, 0.001f)
    }

    @Test
    fun yoloTransposed_autoAppliesSigmoidWhenLogitsDetected() {
        val numAnchors = 16
        val channels = 6 // 4 bbox + 2 classes
        val data = FloatArray(channels * numAnchors) { -6.0f }
        // Fill coords in pixels and set anchor 5 class 0 logit = +2.5 (~0.924 prob)
        for (i in 0 until numAnchors) {
            data[0 * numAnchors + i] = 320f
            data[1 * numAnchors + i] = 320f
            data[2 * numAnchors + i] = 100f
            data[3 * numAnchors + i] = 100f
        }
        data[4 * numAnchors + 5] = 2.5f

        val meta = OnnxModelMetadata(
            id = "custom",
            fileName = "custom.onnx",
            filePath = "/tmp/custom.onnx",
            precisionLabel = "FP32",
            taskMode = VisionTaskMode.OBJECT_DETECTION,
            inputTensorName = "images",
            inputTensorShapeText = "1x3x640x640 NCHW",
            inputWidth = 640,
            inputHeight = 640,
            isNchw = true,
            isFloatInput = true,
            bgrOrder = false,
            normalizeMean = floatArrayOf(0f, 0f, 0f),
            normalizeStd = floatArrayOf(255f, 255f, 255f),
            decoderHint = "auto",
            acceleratorLabel = "CPU (XNNPACK)",
            manifestValid = false,
            manifestStatusText = "Auto-Inspected",
            labels = emptyList(),
            fileSizeBytes = 1024L,
            inputSpecs = emptyList(),
            outputSpecs = emptyList(),
            summarySubtext = "Object Detection",
        )
        val tf = LetterboxTransform(640, 640, 640, 640, 1f, 0f, 0f)
        val out = TaskOutputDecoders.decode(
            tensors = listOf(TaskOutputDecoders.RawTensor("output0", longArrayOf(1L, 6L, numAnchors.toLong()), data)),
            metadata = meta,
            activeTask = VisionTaskMode.OBJECT_DETECTION,
            transform = tf,
            confThreshold = 0.50f,
            iouThreshold = 0.45f,
            enrolledFaces = emptyList(),
        )
        assertEquals(1, out.detections.size)
        assertEquals("class_0", out.detections.first().label)
        assertTrue(out.detections.first().confidence > 0.90f)
    }

    @Test
    fun executionProviderSettings_defaultsToAutoAndMigratesLegacyValues() {
        assertEquals(ExecutionProviderOption.AUTO, RuntimeSettings().executionProvider)
        assertEquals(ExecutionProviderOption.AUTO, SettingsRepository.parseExecutionProvider(null))
        assertEquals(ExecutionProviderOption.XNNPACK, SettingsRepository.parseExecutionProvider("CPU_XNNPACK"))
        assertEquals(ExecutionProviderOption.NPU, SettingsRepository.parseExecutionProvider("NNAPI"))
        assertEquals(ExecutionProviderOption.NPU, SettingsRepository.parseExecutionProvider("NNAPI_FP16"))
        assertEquals(ExecutionProviderOption.GPU, SettingsRepository.parseExecutionProvider("GPU"))
        assertEquals(ExecutionProviderOption.CPU, SettingsRepository.parseExecutionProvider("CPU"))
        assertEquals(ExecutionProviderOption.AUTO, SettingsRepository.parseExecutionProvider("UNKNOWN_LEGACY"))
    }

    @Test
    fun yolo11Coco80Class_decodesStandardUltralyticsOutput() {
        val numAnchors = 100
        val channels = 84 // 4 bbox + 80 COCO classes
        val data = FloatArray(channels * numAnchors)
        val a = 15
        data[0 * numAnchors + a] = 320f
        data[1 * numAnchors + a] = 240f
        data[2 * numAnchors + a] = 160f
        data[3 * numAnchors + a] = 120f
        // Class 64 = "mouse" in COCO
        data[(4 + 64) * numAnchors + a] = 0.87f

        val meta = OnnxModelMetadata(
            id = "yolo11n_coco",
            fileName = "yolo11n_coco.onnx",
            filePath = "/tmp/yolo11n_coco.onnx",
            precisionLabel = "FP32",
            taskMode = VisionTaskMode.OBJECT_DETECTION,
            inputTensorName = "images",
            inputTensorShapeText = "1x3x640x640 NCHW",
            inputWidth = 640,
            inputHeight = 640,
            isNchw = true,
            isFloatInput = true,
            bgrOrder = false,
            normalizeMean = floatArrayOf(0f, 0f, 0f),
            normalizeStd = floatArrayOf(255f, 255f, 255f),
            decoderHint = "auto",
            acceleratorLabel = "XNNPACK (4T SIMD)",
            manifestValid = true,
            manifestStatusText = "ONNX Metadata (80 classes)",
            labels = emptyList(), // Verify 80-class COCO fallback works even if labels list is empty
            fileSizeBytes = 10_000L,
            inputSpecs = emptyList(),
            outputSpecs = emptyList(),
            summarySubtext = "Object Detection, 80 classes",
        )
        val tf = LetterboxTransform(640, 640, 640, 640, 1f, 0f, 0f)
        val out = TaskOutputDecoders.decode(
            tensors = listOf(TaskOutputDecoders.RawTensor("output0", longArrayOf(1L, 84L, numAnchors.toLong()), data)),
            metadata = meta,
            activeTask = VisionTaskMode.OBJECT_DETECTION,
            transform = tf,
            confThreshold = 0.50f,
            iouThreshold = 0.45f,
            enrolledFaces = emptyList(),
        )
        assertEquals(1, out.detections.size)
        assertEquals("mouse", out.detections.first().label)
        assertEquals(64, out.detections.first().classId)
        assertEquals(0.87f, out.detections.first().confidence, 0.001f)
    }

    @Test
    fun yolo11TfliteNormalized_decodesNhWcLiteRtOutputAccurately() {
        val numAnchors = 100
        val channels = 84
        val data = FloatArray(channels * numAnchors)
        val a = 12
        // Ultralytics .tflite emits normalized [0..1] box coords (e.g., 0.50, 0.50, 0.25, 0.30)
        data[0 * numAnchors + a] = 0.50f
        data[1 * numAnchors + a] = 0.50f
        data[2 * numAnchors + a] = 0.25f
        data[3 * numAnchors + a] = 0.30f
        data[(4 + 0) * numAnchors + a] = 0.91f // class 0 = "person"

        val meta = OnnxModelMetadata(
            id = "yolo11n_tflite",
            fileName = "yolo11n_litert_gpu_fp16_416.tflite",
            filePath = "/tmp/yolo11n_litert_gpu_fp16_416.tflite",
            precisionLabel = "FP16",
            taskMode = VisionTaskMode.OBJECT_DETECTION,
            inputTensorName = "images",
            inputTensorShapeText = "1x416x416x3 NHWC",
            inputWidth = 416,
            inputHeight = 416,
            isNchw = false,
            isFloatInput = true,
            bgrOrder = false,
            normalizeMean = floatArrayOf(0f, 0f, 0f),
            normalizeStd = floatArrayOf(255f, 255f, 255f),
            decoderHint = "yolo_v8",
            acceleratorLabel = "LiteRT GPU FP16",
            runtimeType = com.example.model.ModelRuntimeType.LITERT,
            manifestValid = true,
            manifestStatusText = "TFLite Metadata (80 classes)",
            labels = emptyList(),
            fileSizeBytes = 5_000L,
            inputSpecs = emptyList(),
            outputSpecs = emptyList(),
            summarySubtext = "Object Detection",
        )
        val tf = LetterboxTransform(416, 416, 416, 416, 1f, 0f, 0f)
        val out = TaskOutputDecoders.decode(
            tensors = listOf(TaskOutputDecoders.RawTensor("Identity", longArrayOf(1L, 84L, numAnchors.toLong()), data)),
            metadata = meta,
            activeTask = VisionTaskMode.OBJECT_DETECTION,
            transform = tf,
            confThreshold = 0.50f,
            iouThreshold = 0.45f,
            enrolledFaces = emptyList(),
        )
        assertEquals(1, out.detections.size)
        val det = out.detections.first()
        assertEquals("person", det.label)
        assertEquals(0.375f, det.box.left, 0.01f)
        assertEquals(0.35f, det.box.top, 0.01f)
        assertEquals(0.625f, det.box.right, 0.01f)
        assertEquals(0.65f, det.box.bottom, 0.01f)
    }

    @Test
    fun tfliteFlatBufferInspector_parsesShapesAndQuantizationParameters() {
        // Minimal valid TFL3 FlatBuffer matching schema.fbs:
        // Model (root) -> subgraphs[0] -> tensors[input(INT8 1x416x416x3), output(INT8 1x84x3549)]
        val fb = buildMinimalSyntheticTfliteFlatBuffer()
        val inspection = com.example.engine.TfliteFlatBufferInspector.inspect(fb)

        assertEquals(1, inspection.inputs.size)
        assertEquals(1, inspection.outputs.size)
        val inp = inspection.inputs[0]
        assertEquals("images", inp.name)
        assertEquals("INT8", inp.dataType)
        assertTrue(longArrayOf(1L, 416L, 416L, 3L).contentEquals(inp.shape))
        assertEquals(0.003921569f, inp.quantScale, 1e-6f)
        assertEquals(-128, inp.quantZeroPoint)

        val out = inspection.outputs[0]
        assertEquals("output0", out.name)
        assertEquals("INT8", out.dataType)
        assertTrue(longArrayOf(1L, 84L, 3549L).contentEquals(out.shape))
        assertEquals(0.008f, out.quantScale, 1e-6f)
        assertEquals(-120, out.quantZeroPoint)
    }

    @Test
    fun rawFrameMappingHelper_mapsRotationsAndMirrorOffsetsCorrectly() {
        // 4x2 raw frame rotated 90 deg becomes 2x4 upright, letterboxed into 4x4 (padX=1..3, activeY=0..4)
        val rot90 = RawFrameMappingHelper.buildAxisByteOffsets(
            rawWidth = 4,
            rawHeight = 2,
            rowStride = 16,
            pixelStride = 4,
            rotationDegrees = 90,
            mirrorHorizontally = false,
            targetWidth = 4,
            targetHeight = 4,
        )
        assertEquals(1, rot90.activeX0)
        assertEquals(3, rot90.activeX1)
        assertEquals(0, rot90.activeY0)
        assertEquals(4, rot90.activeY1)
        // Top-left of upright (ux=0 at tx=1, uy=0 at ty=0) comes from raw (rx=0, ry=1) -> byteOffset 1*16 + 0 = 16
        assertEquals(16, rot90.xTerms[1] + rot90.yTerms[0])
        // Bottom-right of upright (ux=1 at tx=2, uy=3 at ty=3) comes from raw (rx=3, ry=0) -> byteOffset 0*16 + 3*4 = 12
        assertEquals(12, rot90.xTerms[2] + rot90.yTerms[3])

        // Verify horizontal mirroring swaps left/right raw columns cleanly at 0 deg
        val mirror0 = RawFrameMappingHelper.buildAxisByteOffsets(
            rawWidth = 4,
            rawHeight = 4,
            rowStride = 16,
            pixelStride = 4,
            rotationDegrees = 0,
            mirrorHorizontally = true,
            targetWidth = 4,
            targetHeight = 4,
        )
        assertEquals(12, mirror0.xTerms[0])
        assertEquals(0, mirror0.xTerms[3])
    }

    @Test
    fun yoloTransposed_samplesStridedAnchorsAcrossDeepFpnLayers() {
        val numAnchors = 8400
        val channels = 84
        val data = FloatArray(channels * numAnchors)
        // First 64 anchors stay near 0 (normalized-looking), while deep anchor 8122 (in 20x20 head, sampled by stride 131) holds pixel coords
        val a = 8122
        data[0 * numAnchors + a] = 320f
        data[1 * numAnchors + a] = 320f
        data[2 * numAnchors + a] = 120f
        data[3 * numAnchors + a] = 140f
        data[(4 + 0) * numAnchors + a] = 0.88f

        val meta = OnnxModelMetadata(
            id = "yolo11_strided",
            fileName = "yolo11n.tflite",
            filePath = "/tmp/yolo11n.tflite",
            precisionLabel = "INT8",
            taskMode = VisionTaskMode.OBJECT_DETECTION,
            inputTensorName = "images",
            inputTensorShapeText = "1x640x640x3 NHWC",
            inputWidth = 640,
            inputHeight = 640,
            isNchw = false,
            isFloatInput = true,
            bgrOrder = false,
            normalizeMean = floatArrayOf(0f, 0f, 0f),
            normalizeStd = floatArrayOf(255f, 255f, 255f),
            decoderHint = "yolo_v8",
            acceleratorLabel = "LiteRT XNNPACK (4T)",
            runtimeType = com.example.model.ModelRuntimeType.LITERT,
            manifestValid = true,
            manifestStatusText = "LiteRT Manifest Valid",
            labels = emptyList(),
            fileSizeBytes = 10_000L,
            inputSpecs = emptyList(),
            outputSpecs = emptyList(),
            summarySubtext = "Object Detection",
        )
        val tf = LetterboxTransform(640, 640, 640, 640, 1f, 0f, 0f)
        val out = TaskOutputDecoders.decode(
            tensors = listOf(TaskOutputDecoders.RawTensor("Identity", longArrayOf(1L, 84L, numAnchors.toLong()), data)),
            metadata = meta,
            activeTask = VisionTaskMode.OBJECT_DETECTION,
            transform = tf,
            confThreshold = 0.25f,
            iouThreshold = 0.45f,
            enrolledFaces = emptyList(),
        )
        assertEquals(1, out.detections.size)
        val det = out.detections.first()
        assertEquals("person", det.label)
        assertEquals(0.406f, det.box.left, 0.02f)
        assertEquals(0.594f, det.box.right, 0.02f)
    }

    @Test
    fun colabUrlResolver_handlesBlankRepoAndGithubUrls() {
        assertEquals(
            SettingsRepository.DEFAULT_COLAB_URL,
            SettingsRepository.resolveColabNotebookUrl(""),
        )
        assertEquals(
            SettingsRepository.DEFAULT_COLAB_URL,
            SettingsRepository.resolveColabNotebookUrl("<OWNER>/<REPO>"),
        )
        assertEquals(
            SettingsRepository.DEFAULT_COLAB_URL,
            SettingsRepository.resolveColabNotebookUrl(SettingsRepository.DEFAULT_COLAB_REPO),
        )
        assertEquals(
            "https://colab.research.google.com/github/alice/mobile-vision/blob/main/tools/Mobile_Vision_Model_Converter.ipynb",
            SettingsRepository.resolveColabNotebookUrl("alice/mobile-vision"),
        )
        assertEquals(
            "https://colab.research.google.com/github/alice/mobile-vision/blob/main/tools/Mobile_Vision_Model_Converter.ipynb",
            SettingsRepository.resolveColabNotebookUrl("https://github.com/alice/mobile-vision/"),
        )
        assertEquals(
            "https://colab.research.google.com/github/alice/mobile-vision/blob/dev/tools/Mobile_Vision_Model_Converter.ipynb",
            SettingsRepository.resolveColabNotebookUrl("https://github.com/alice/mobile-vision/blob/dev/tools/Mobile_Vision_Model_Converter.ipynb"),
        )
        assertEquals(
            "https://colab.research.google.com/drive/1AbCdEfGhIjKlMnOpQrStUvWxYz",
            SettingsRepository.resolveColabNotebookUrl("https://colab.research.google.com/drive/1AbCdEfGhIjKlMnOpQrStUvWxYz"),
        )
    }

    @Test
    fun tracker_respectsLineZoneTogglesAndDirectionalModes() {
        val tracker = VisionTrackerAndAnalytics()
        val lineBase = LineCrossingConfig(
            enabled = true,
            start = NormalizedPoint(0.1f, 0.5f),
            end = NormalizedPoint(0.9f, 0.5f),
            directionMode = LineDirectionMode.IN_ONLY,
            flipDirection = false,
        )
        val zoneDisabled = ZonePolygonConfig(
            enabled = false,
            vertices = listOf(
                NormalizedPoint(0.2f, 0.6f),
                NormalizedPoint(0.8f, 0.6f),
                NormalizedPoint(0.8f, 0.9f),
                NormalizedPoint(0.2f, 0.9f),
            ),
        )

        val above = listOf(DetectionResult(NormalizedBox(0.4f, 0.35f, 0.6f, 0.45f), "person", 0, 0.9f))
        val below = listOf(DetectionResult(NormalizedBox(0.4f, 0.62f, 0.6f, 0.78f), "person", 0, 0.9f))

        // 1) Cross IN (downward): IN_ONLY counts +1, Zone disabled keeps inZone=false & occupancy=0
        tracker.processFrame(above, lineBase, zoneDisabled, nowMs = 1000L, enableTracking = true)
        val (dIn, aIn) = tracker.processFrame(below, lineBase, zoneDisabled, nowMs = 2000L, enableTracking = true)
        assertFalse(dIn.first().inZone)
        assertEquals(1, aIn.lineCrossIn)
        assertEquals(0, aIn.lineCrossOut)
        assertEquals(1, aIn.totalLineCross)
        assertEquals(0, aIn.zoneOccupancy)

        // 2) Cross back upward (OUT) while IN_ONLY -> OUT is ignored
        val (_, aStillInOnly) = tracker.processFrame(above, lineBase, zoneDisabled, nowMs = 3000L, enableTracking = true)
        assertEquals(1, aStillInOnly.lineCrossIn)
        assertEquals(0, aStillInOnly.lineCrossOut)
        assertEquals(1, aStillInOnly.totalLineCross)

        // 3) Flip line direction + OUT_ONLY: moving downward now counts as OUT
        val flippedOutLine = lineBase.copy(directionMode = LineDirectionMode.OUT_ONLY, flipDirection = true)
        val (_, aFlippedOut) = tracker.processFrame(below, flippedOutLine, zoneDisabled, nowMs = 4000L, enableTracking = true)
        assertEquals(1, aFlippedOut.lineCrossOut)
        assertEquals(1, aFlippedOut.totalLineCross)

        // 4) Zone Counting ENTER_AND_EXIT while Line is disabled
        tracker.resetAnalytics()
        val lineDisabled = lineBase.copy(enabled = false)
        val zoneBoth = zoneDisabled.copy(enabled = true, directionMode = ZoneDirectionMode.ENTER_AND_EXIT)
        tracker.processFrame(above, lineDisabled, zoneBoth, nowMs = 5000L, enableTracking = true)
        val (dEntered, aEntered) = tracker.processFrame(below, lineDisabled, zoneBoth, nowMs = 6000L, enableTracking = true)
        assertTrue(dEntered.first().inZone)
        assertEquals(0, aEntered.totalLineCross)
        assertEquals(1, aEntered.zoneOccupancy)
        assertEquals(1, aEntered.zoneEnterCount)
        assertEquals(0, aEntered.zoneExitCount)
        assertEquals(1, aEntered.totalZoneEvents)

        val (dExited, aExited) = tracker.processFrame(above, lineDisabled, zoneBoth, nowMs = 8000L, enableTracking = true)
        assertFalse(dExited.first().inZone)
        assertEquals(0, aExited.zoneOccupancy)
        assertEquals(1, aExited.zoneEnterCount)
        assertEquals(1, aExited.zoneExitCount)
        assertEquals(2, aExited.totalZoneEvents)
        assertEquals(2, aExited.zoneDwellAvgSec)
    }

    @Test
    fun tracker_suppressesLineAndZoneJitterAndPreservesMatchedTracksWhenOlderTrackExpires() {
        val tracker = VisionTrackerAndAnalytics()
        val line = LineCrossingConfig(
            enabled = true,
            start = NormalizedPoint(0.24f, 0.50f),
            end = NormalizedPoint(0.76f, 0.50f),
        )
        val zone = ZonePolygonConfig(
            enabled = true,
            vertices = listOf(
                NormalizedPoint(0.25f, 0.60f),
                NormalizedPoint(0.75f, 0.60f),
                NormalizedPoint(0.75f, 0.85f),
                NormalizedPoint(0.25f, 0.85f),
            ),
        )

        // Default portrait 20:9 FILL_CENTER safe bounds (visible X ~ 0.20..0.80)
        assertTrue(line.start.x in 0.20f..0.80f)
        assertTrue(line.end.x in 0.20f..0.80f)
        assertTrue(zone.vertices.all { it.x in 0.20f..0.80f })

        // Spawn Track 0 (left) and Track 1 (center, near line at y=0.50)
        val leftObj = DetectionResult(NormalizedBox(0.22f, 0.20f, 0.30f, 0.32f), "person", 0, 0.9f)
        val centerTop = DetectionResult(NormalizedBox(0.45f, 0.45f, 0.55f, 0.54f), "person", 0, 0.9f) // cy=0.495
        val centerBot = DetectionResult(NormalizedBox(0.45f, 0.46f, 0.55f, 0.55f), "person", 0, 0.9f) // cy=0.505
        val (d0, _) = tracker.processFrame(listOf(leftObj, centerTop), line, zone, nowMs = 100L, enableTracking = true)
        val track1Id = d0[1].trackId

        // Track 0 disappears while Track 1 jitters across y=0.50 (+-0.005 < deadband 0.012) for 15 frames.
        // Removing expired Track 0 at index 0 MUST NOT corrupt or drop Track 1!
        for (frame in 1..15) {
            val jitterDet = if (frame % 2 == 0) centerTop else centerBot
            val (d, a) = tracker.processFrame(listOf(jitterDet), line, zone, nowMs = 100L + frame * 50L, enableTracking = true)
            assertEquals("Track 1 must keep its ID after Track 0 expires", track1Id, d.first().trackId)
            assertEquals("Stationary jitter across line must not increment crossings", 0, a.totalLineCross)
        }

        // Dragging the line across a stationary track must re-anchor without triggering fake crossings
        val movedLine = line.copy(start = NormalizedPoint(0.24f, 0.30f), end = NormalizedPoint(0.76f, 0.30f))
        val (_, aAfterMove) = tracker.processFrame(listOf(centerBot), movedLine, zone, nowMs = 1500L, enableTracking = true)
        assertEquals(0, aAfterMove.totalLineCross)

        // Single-frame edge jitter on zone boundary (cy=0.597 -> 0.603 -> 0.597, < 0.008 hysteresis) must not count enter+exit
        val justOutsideZone = DetectionResult(NormalizedBox(0.45f, 0.547f, 0.55f, 0.647f), "person", 0, 0.9f) // cy=0.597
        val justInsideZone = DetectionResult(NormalizedBox(0.45f, 0.553f, 0.55f, 0.653f), "person", 0, 0.9f) // cy=0.603
        tracker.processFrame(listOf(justOutsideZone), movedLine, zone, nowMs = 2000L, enableTracking = true)
        tracker.processFrame(listOf(justInsideZone), movedLine, zone, nowMs = 2100L, enableTracking = true)
        val (_, aEdgeJitter) = tracker.processFrame(listOf(justOutsideZone), movedLine, zone, nowMs = 2200L, enableTracking = true)
        assertEquals(0, aEdgeJitter.zoneEnterCount)
        assertEquals(0, aEdgeJitter.zoneExitCount)
    }

    @Test
    fun liteRtLayoutResolution_prefersUnambiguousTensorShapeOverStaleManifest() {
        // litert-torch NCHW [1, 3, 416, 416] must resolve to NCHW even if manifest says "NHWC"
        assertTrue(
            LiteRtEngineManager.resolveIsNchwLayout(
                longArrayOf(1L, 3L, 416L, 416L),
                manifestLayout = "NHWC",
            )
        )
        // onnx2tf NHWC [1, 416, 416, 3] must resolve to NHWC even if manifest says "NCHW"
        assertFalse(
            LiteRtEngineManager.resolveIsNchwLayout(
                longArrayOf(1L, 416L, 416L, 3L),
                manifestLayout = "NCHW",
            )
        )
        // Ambiguous / non-4D shapes still honor manifest hint, falling back to defaultNchw
        assertTrue(
            LiteRtEngineManager.resolveIsNchwLayout(
                longArrayOf(1L, 3L, 3L, 3L),
                manifestLayout = "NCHW",
            )
        )
        assertFalse(
            LiteRtEngineManager.resolveIsNchwLayout(
                longArrayOf(1L, 3L, 3L, 3L),
                manifestLayout = "NHWC",
            )
        )
        assertTrue(
            LiteRtEngineManager.resolveIsNchwLayout(
                longArrayOf(1L, 3L, 3L, 3L),
                manifestLayout = null,
                defaultNchw = true,
            )
        )
    }

    @Test
    fun tracker_skipsTrajectoryAndSummaryAllocationsWhenDisabled() {
        val tracker = VisionTrackerAndAnalytics()
        val line = LineCrossingConfig(
            enabled = true,
            start = NormalizedPoint(0.1f, 0.5f),
            end = NormalizedPoint(0.9f, 0.5f),
        )
        val zone = ZonePolygonConfig(enabled = false)

        val above = listOf(DetectionResult(NormalizedBox(0.4f, 0.35f, 0.6f, 0.45f), "person", 0, 0.9f))
        val below = listOf(DetectionResult(NormalizedBox(0.4f, 0.62f, 0.6f, 0.78f), "person", 0, 0.9f))

        val (d1, _) = tracker.processFrame(
            rawDetections = above,
            lineConfig = line,
            zoneConfig = zone,
            nowMs = 1000L,
            enableTracking = true,
            includeTrajectories = false,
            computeStaticSummary = false,
        )
        val (d2, a2) = tracker.processFrame(
            rawDetections = below,
            lineConfig = line,
            zoneConfig = zone,
            nowMs = 2000L,
            enableTracking = true,
            includeTrajectories = false,
            computeStaticSummary = false,
        )
        assertEquals(d1.first().trackId, d2.first().trackId)
        assertTrue("Trajectories should stay empty when includeTrajectories=false", d2.first().trajectory.isEmpty())
        assertEquals("Objects", a2.staticCountLabel)
        assertEquals("Line crossing count must still increment", 1, a2.totalLineCross)
    }

    /**
     * Constructs a valid little-endian TFL3 FlatBuffer matching Google TFLite schema.fbs:
     * Model { subgraphs (field 2), description (field 3) }
     * SubGraph { tensors (field 0), inputs (field 1), outputs (field 2) }
     * Tensor { shape (field 0), type (field 1), name (field 3), quantization (field 4) }
     * QuantizationParameters { scale (field 2), zero_point (field 3) }
     */
    private fun buildMinimalSyntheticTfliteFlatBuffer(): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        fun align4() {
            while (out.size() % 4 != 0) out.write(0)
        }
        fun writeU16(v: Int) {
            out.write(v and 0xFF)
            out.write((v ushr 8) and 0xFF)
        }
        fun writeI32(v: Int) {
            out.write(v and 0xFF)
            out.write((v ushr 8) and 0xFF)
            out.write((v ushr 16) and 0xFF)
            out.write((v ushr 24) and 0xFF)
        }
        fun writeI64(v: Long) {
            for (b in 0..7) out.write(((v ushr (b * 8)) and 0xFF).toInt())
        }
        fun patchI32(buf: ByteArray, pos: Int, value: Int) {
            buf[pos] = (value and 0xFF).toByte()
            buf[pos + 1] = ((value ushr 8) and 0xFF).toByte()
            buf[pos + 2] = ((value ushr 16) and 0xFF).toByte()
            buf[pos + 3] = ((value ushr 24) and 0xFF).toByte()
        }

        // Header placeholder: [root_offset: i32][TFL3]
        writeI32(0)
        out.write('T'.code)
        out.write('F'.code)
        out.write('L'.code)
        out.write('3'.code)

        fun writeString(s: String): Int {
            align4()
            val pos = out.size()
            val bytes = s.toByteArray(Charsets.UTF_8)
            writeI32(bytes.size)
            out.write(bytes)
            out.write(0)
            return pos
        }
        fun writeIntVec(vals: IntArray): Int {
            align4()
            val pos = out.size()
            writeI32(vals.size)
            vals.forEach(::writeI32)
            return pos
        }
        fun writeFloatVec(vals: FloatArray): Int {
            align4()
            val pos = out.size()
            writeI32(vals.size)
            vals.forEach { writeI32(java.lang.Float.floatToRawIntBits(it)) }
            return pos
        }
        fun writeLongVec(vals: LongArray): Int {
            align4()
            val pos = out.size()
            writeI32(vals.size)
            vals.forEach(::writeI64)
            return pos
        }

        val patches = mutableListOf<Pair<Int, Int>>() // (offsetFieldPos, targetPos)

        fun writeQuantTable(scale: Float, zp: Long): Int {
            val scaleVec = writeFloatVec(floatArrayOf(scale))
            val zpVec = writeLongVec(longArrayOf(zp))
            align4()
            val vtPos = out.size()
            writeU16(12) // vtable size: 4 + 4*2
            writeU16(12) // table size
            writeU16(0)  // field 0 (min)
            writeU16(0)  // field 1 (max)
            writeU16(4)  // field 2 (scale)
            writeU16(8)  // field 3 (zero_point)
            align4()
            val tblPos = out.size()
            writeI32(tblPos - vtPos)
            val sField = out.size(); writeI32(0); patches += sField to scaleVec
            val zField = out.size(); writeI32(0); patches += zField to zpVec
            return tblPos
        }

        fun writeTensorTable(name: String, shape: IntArray, typeByte: Int, quantTbl: Int): Int {
            val namePos = writeString(name)
            val shapeVec = writeIntVec(shape)
            align4()
            val vtPos = out.size()
            writeU16(14) // vtable size: 4 + 5*2
            writeU16(20) // table size
            writeU16(4)  // field 0: shape
            writeU16(8)  // field 1: type (uint8)
            writeU16(0)  // field 2: buffer
            writeU16(12) // field 3: name
            writeU16(16) // field 4: quantization
            align4()
            val tblPos = out.size()
            writeI32(tblPos - vtPos)
            val shField = out.size(); writeI32(0); patches += shField to shapeVec
            out.write(typeByte); out.write(0); out.write(0); out.write(0)
            val nmField = out.size(); writeI32(0); patches += nmField to namePos
            val qField = out.size(); writeI32(0); patches += qField to quantTbl
            return tblPos
        }

        val qIn = writeQuantTable(0.003921569f, -128L)
        val tIn = writeTensorTable("images", intArrayOf(1, 416, 416, 3), 9 /* INT8 */, qIn)
        val qOut = writeQuantTable(0.008f, -120L)
        val tOut = writeTensorTable("output0", intArrayOf(1, 84, 3549), 9 /* INT8 */, qOut)

        // SubGraph vectors
        align4()
        val tensorsVec = out.size()
        writeI32(2)
        val t0Field = out.size(); writeI32(0); patches += t0Field to tIn
        val t1Field = out.size(); writeI32(0); patches += t1Field to tOut
        val inputsVec = writeIntVec(intArrayOf(0))
        val outputsVec = writeIntVec(intArrayOf(1))

        align4()
        val sgVt = out.size()
        writeU16(10) // 4 + 3*2
        writeU16(16)
        writeU16(4)  // field 0: tensors
        writeU16(8)  // field 1: inputs
        writeU16(12) // field 2: outputs
        align4()
        val sgTbl = out.size()
        writeI32(sgTbl - sgVt)
        val fTen = out.size(); writeI32(0); patches += fTen to tensorsVec
        val fInp = out.size(); writeI32(0); patches += fInp to inputsVec
        val fOut = out.size(); writeI32(0); patches += fOut to outputsVec

        // Model subgraphs vector
        align4()
        val sgVec = out.size()
        writeI32(1)
        val sgSlot = out.size(); writeI32(0); patches += sgSlot to sgTbl

        align4()
        val mVt = out.size()
        writeU16(10) // 4 + 3*2
        writeU16(8)
        writeU16(0)  // field 0: version
        writeU16(0)  // field 1: operator_codes
        writeU16(4)  // field 2: subgraphs
        align4()
        val rootPos = out.size()
        writeI32(rootPos - mVt)
        val mSgField = out.size(); writeI32(0); patches += mSgField to sgVec

        val bytes = out.toByteArray()
        patchI32(bytes, 0, rootPos)
        for ((fieldPos, targetPos) in patches) {
            patchI32(bytes, fieldPos, targetPos - fieldPos)
        }
        return bytes
    }
}
