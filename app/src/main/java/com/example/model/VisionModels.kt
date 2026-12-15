package com.example.model

import kotlinx.serialization.Serializable

enum class VisionTaskMode(
    val title: String,
    val shortLabel: String,
) {
    OBJECT_DETECTION("Object Detection", "Obj Detect"),
    FACE_RECOGNITION("Face & Object Tracking", "Face Recog"),
    TRACKING("Object Tracking", "Tracking"),
    LINE_CROSSING("Line Crossing", "Line Count"),
    STATIC_COUNTING("Static Counting", "Static Count"),
    POSE_ESTIMATION("Pose Estimation", "Pose"),
    CLASSIFICATION("Classification", "Classify"),
}

enum class InputSourceMode {
    LIVE_CAMERA,
    STATIC_IMAGE,
}

enum class ModelRuntimeType(val badge: String, val engineName: String) {
    ONNX_RUNTIME("ONNX", "ONNX Runtime 1.24"),
    LITERT("LiteRT", "LiteRT 2.3 GPU/NPU"),
}

enum class ExecutionProviderOption(
    val label: String,
    val subtitle: String,
) {
    AUTO("Auto (Best HW)", "GPU FP16 -> NPU -> NEON"),
    GPU("GPU Delegate", "LiteRT OpenCL / OpenGL FP16"),
    NPU("NPU / NNAPI", "Hardware NPU / INT8 Delegate"),
    XNNPACK("NEON XNNPACK", "ARM SIMD + Weight Cache"),
    CPU("Standard CPU", "Baseline Multi-Thread CPU"),
}

@Serializable
data class ModelManifest(
    val name: String? = null,
    val task: String? = null,
    val precision: String? = null,
    val decoder: String? = null,
    val inputWidth: Int? = null,
    val inputHeight: Int? = null,
    val layout: String? = null,
    val bgrOrder: Boolean = false,
    val normalizeMean: List<Float>? = null,
    val normalizeStd: List<Float>? = null,
    val labels: List<String> = emptyList(),
)

@Serializable
data class RecentModelEntry(
    val id: String,
    val fileName: String,
    val filePath: String,
    val manifestPath: String? = null,
    val labelsPath: String? = null,
    val precisionLabel: String = "FP32",
    val taskName: String = VisionTaskMode.OBJECT_DETECTION.name,
    val summaryText: String = "",
    val lastUsedEpochMs: Long = 0L,
)

data class TensorSpec(
    val name: String,
    val shape: LongArray,
    val dataType: String,
    val quantScale: Float = 1f,
    val quantZeroPoint: Int = 0,
) {
    fun formattedShape(): String = shape.joinToString("x") { if (it <= 0) "1" else it.toString() }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is TensorSpec) return false
        return name == other.name &&
            shape.contentEquals(other.shape) &&
            dataType == other.dataType &&
            quantScale == other.quantScale &&
            quantZeroPoint == other.quantZeroPoint
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + shape.contentHashCode()
        result = 31 * result + dataType.hashCode()
        result = 31 * result + quantScale.hashCode()
        result = 31 * result + quantZeroPoint
        return result
    }
}

data class OnnxModelMetadata(
    val id: String,
    val fileName: String,
    val filePath: String,
    val precisionLabel: String,
    val taskMode: VisionTaskMode,
    val inputTensorName: String,
    val inputTensorShapeText: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val isNchw: Boolean,
    val isFloatInput: Boolean,
    val isFloat16Input: Boolean = false,
    val isSignedInt8Input: Boolean = false,
    val inputQuantScale: Float = 1f,
    val inputQuantZeroPoint: Int = 0,
    val bgrOrder: Boolean,
    val normalizeMean: FloatArray,
    val normalizeStd: FloatArray,
    val decoderHint: String,
    val acceleratorLabel: String,
    val runtimeType: ModelRuntimeType = ModelRuntimeType.ONNX_RUNTIME,
    val manifestValid: Boolean,
    val manifestStatusText: String,
    val labels: List<String>,
    val fileSizeBytes: Long,
    val inputSpecs: List<TensorSpec>,
    val outputSpecs: List<TensorSpec>,
    val summarySubtext: String,
)

data class NormalizedPoint(
    val x: Float,
    val y: Float,
)

data class NormalizedBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
}

data class KeypointResult(
    val x: Float,
    val y: Float,
    val confidence: Float,
)

data class DetectionResult(
    val box: NormalizedBox,
    val label: String,
    val classId: Int,
    val confidence: Float,
    val trackId: Int? = null,
    val trajectory: List<NormalizedPoint> = emptyList(),
    val keypoints: List<KeypointResult> = emptyList(),
    val matchedFaceName: String? = null,
    val matchedFaceScore: Float? = null,
    val isEnrolledFace: Boolean = false,
    val inZone: Boolean = false,
    val embedding: FloatArray? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DetectionResult) return false
        return box == other.box &&
            label == other.label &&
            classId == other.classId &&
            confidence == other.confidence &&
            trackId == other.trackId &&
            trajectory == other.trajectory &&
            keypoints == other.keypoints &&
            matchedFaceName == other.matchedFaceName &&
            matchedFaceScore == other.matchedFaceScore &&
            isEnrolledFace == other.isEnrolledFace &&
            inZone == other.inZone &&
            (embedding?.contentEquals(other.embedding) ?: (other.embedding == null))
    }

    override fun hashCode(): Int {
        var result = box.hashCode()
        result = 31 * result + label.hashCode()
        result = 31 * result + classId
        result = 31 * result + confidence.hashCode()
        result = 31 * result + (trackId ?: 0)
        return result
    }
}

enum class LineDirectionMode(
    val label: String,
    val shortLabel: String,
) {
    BIDIRECTIONAL("Both (IN & OUT)", "Both"),
    IN_ONLY("IN Only", "IN Only"),
    OUT_ONLY("OUT Only", "OUT Only"),
}

enum class ZoneDirectionMode(
    val label: String,
    val shortLabel: String,
) {
    ENTER_AND_EXIT("Enter & Exit", "Both"),
    ENTER_ONLY("Enter Only", "Enter"),
    EXIT_ONLY("Exit Only", "Exit"),
    OCCUPANCY_ONLY("Inside Only", "Inside"),
}

data class LineCrossingConfig(
    val enabled: Boolean = true,
    val start: NormalizedPoint = NormalizedPoint(0.24f, 0.48f),
    val end: NormalizedPoint = NormalizedPoint(0.76f, 0.42f),
    val directionMode: LineDirectionMode = LineDirectionMode.BIDIRECTIONAL,
    val flipDirection: Boolean = false,
)

data class ZonePolygonConfig(
    val enabled: Boolean = true,
    val name: String = "ZONE A",
    val subtitle: String = "Entrance Area",
    val directionMode: ZoneDirectionMode = ZoneDirectionMode.ENTER_AND_EXIT,
    val vertices: List<NormalizedPoint> = listOf(
        NormalizedPoint(0.32f, 0.56f),
        NormalizedPoint(0.68f, 0.54f),
        NormalizedPoint(0.75f, 0.72f),
        NormalizedPoint(0.25f, 0.74f),
    ),
)

data class AnalyticsSnapshot(
    val trackedCount: Int = 0,
    val lineCrossIn: Int = 0,
    val lineCrossOut: Int = 0,
    val totalLineCross: Int = 0,
    val zoneOccupancy: Int = 0,
    val zoneEnterCount: Int = 0,
    val zoneExitCount: Int = 0,
    val totalZoneEvents: Int = 0,
    val zoneDwellAvgSec: Int = 0,
    val totalCounted: Int = 0,
    val staticCountLabel: String = "Objects",
    val staticCountValue: Int = 0,
)

data class InferenceMetrics(
    val fps: Int = 0,
    val latencyMs: Float = 0f,
    val preprocessMs: Float = 0f,
    val inferMs: Float = 0f,
    val decodeMs: Float = 0f,
    val detectionCount: Int = 0,
    val topClassification: String? = null,
    val providerActive: String = ExecutionProviderOption.AUTO.label,
)

data class VisionOverlayState(
    val detections: List<DetectionResult> = emptyList(),
    val analytics: AnalyticsSnapshot = AnalyticsSnapshot(),
    val liveFrameWidth: Int = 640,
    val liveFrameHeight: Int = 480,
    val fps: Int = 0,
    val latencyMs: Float = 0f,
    val preprocessMs: Float = 0f,
    val inferMs: Float = 0f,
    val decodeMs: Float = 0f,
    val detectionCount: Int = 0,
    val topClassification: String? = null,
)

@Serializable
data class FaceEnrollment(
    val id: String,
    val name: String,
    val thumbnailPath: String,
    val embedding: List<Float>,
    val createdAtMs: Long,
)

data class RuntimeSettings(
    val executionProvider: ExecutionProviderOption = ExecutionProviderOption.AUTO,
    val numThreads: Int = 4,
    val confidenceThreshold: Float = 0.55f,
    val iouThreshold: Float = 0.45f,
    val targetResolutionWidth: Int = 640,
    val targetResolutionHeight: Int = 480,
    val useFrontCamera: Boolean = false,
    val showTrajectories: Boolean = true,
    val colabNotebookUrl: String = "Muhammad-Yunus/MobileVision",
)
