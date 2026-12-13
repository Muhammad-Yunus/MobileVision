package com.example

import com.example.data.SettingsRepository
import com.example.engine.LetterboxTransform
import com.example.engine.RawFrameMappingHelper
import com.example.engine.TaskOutputDecoders
import com.example.engine.VisionTrackerAndAnalytics
import com.example.model.DetectionResult
import com.example.model.ExecutionProviderOption
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.OnnxModelMetadata
import com.example.model.RuntimeSettings
import com.example.model.VisionTaskMode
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
        assertEquals(ExecutionProviderOption.NNAPI_FP16, SettingsRepository.parseExecutionProvider("NNAPI"))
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
}
