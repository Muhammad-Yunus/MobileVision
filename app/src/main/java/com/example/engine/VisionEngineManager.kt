package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import com.example.model.AnalyticsSnapshot
import com.example.model.FaceEnrollment
import com.example.model.LineCrossingConfig
import com.example.model.ModelManifest
import com.example.model.ModelRuntimeType
import com.example.model.OnnxModelMetadata
import com.example.model.RuntimeSettings
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import java.io.File

/**
 * Dual-engine vision coordinator that seamlessly routes `.tflite` / `.lite` models through
 * LiteRT 2.3.0 (`CompiledModel` GPU FP16 / NPU / XNNPACK) and `.onnx` models through
 * ONNX Runtime Mobile 1.24.3 while sharing a single object tracker & zone/line analytics state.
 */
class VisionEngineManager(context: Context) {

    private val tracker = VisionTrackerAndAnalytics()
    private val onnxEngine = OnnxEngineManager(tracker)
    private val liteRtEngine = LiteRtEngineManager(context, tracker)

    @Volatile
    private var activeRuntime: ModelRuntimeType = ModelRuntimeType.ONNX_RUNTIME

    fun getCurrentMetadata(): OnnxModelMetadata? = when (activeRuntime) {
        ModelRuntimeType.LITERT -> liteRtEngine.getCurrentMetadata()
        ModelRuntimeType.ONNX_RUNTIME -> onnxEngine.getCurrentMetadata()
    }

    fun hasLoadedModel(): Boolean = when (activeRuntime) {
        ModelRuntimeType.LITERT -> liteRtEngine.hasLoadedModel()
        ModelRuntimeType.ONNX_RUNTIME -> onnxEngine.hasLoadedModel()
    }

    fun getAvailableProvidersSummary(): List<String> {
        val litert = liteRtEngine.getAvailableProvidersSummary()
        val ort = onnxEngine.getAvailableProvidersSummary().map { "ORT $it" }
        return (litert + ort).distinct()
    }

    fun resetAnalytics() {
        tracker.resetAnalytics()
    }

    fun hotSwapModel(
        modelId: String,
        modelFile: File,
        manifest: ModelManifest?,
        labelsFromTxt: List<String>,
        settings: RuntimeSettings,
    ): Result<OnnxModelMetadata> {
        val ext = modelFile.extension.lowercase()
        return if (ext == "tflite" || ext == "lite") {
            val res = liteRtEngine.hotSwapModel(
                modelId = modelId,
                modelFile = modelFile,
                manifest = manifest,
                labelsFromTxt = labelsFromTxt,
                settings = settings,
            )
            if (res.isSuccess) {
                onnxEngine.release()
                activeRuntime = ModelRuntimeType.LITERT
            }
            res
        } else {
            val res = onnxEngine.hotSwapModel(
                modelId = modelId,
                modelFile = modelFile,
                manifest = manifest,
                labelsFromTxt = labelsFromTxt,
                settings = settings,
            )
            if (res.isSuccess) {
                liteRtEngine.release()
                activeRuntime = ModelRuntimeType.ONNX_RUNTIME
            }
            res
        }
    }

    fun runInference(
        bitmap: Bitmap,
        activeTask: VisionTaskMode,
        settings: RuntimeSettings,
        lineConfig: LineCrossingConfig,
        zoneConfig: ZonePolygonConfig,
        enrolledFaces: List<FaceEnrollment>,
        isLiveStream: Boolean,
    ): InferenceFrameResult {
        return when (activeRuntime) {
            ModelRuntimeType.LITERT -> liteRtEngine.runInference(
                bitmap = bitmap,
                activeTask = activeTask,
                settings = settings,
                lineConfig = lineConfig,
                zoneConfig = zoneConfig,
                enrolledFaces = enrolledFaces,
                isLiveStream = isLiveStream,
            )
            ModelRuntimeType.ONNX_RUNTIME -> onnxEngine.runInference(
                bitmap = bitmap,
                activeTask = activeTask,
                settings = settings,
                lineConfig = lineConfig,
                zoneConfig = zoneConfig,
                enrolledFaces = enrolledFaces,
                isLiveStream = isLiveStream,
            )
        }
    }

    fun runPreparedInference(
        prepared: PreparedTensorData,
        activeTask: VisionTaskMode,
        settings: RuntimeSettings,
        lineConfig: LineCrossingConfig,
        zoneConfig: ZonePolygonConfig,
        enrolledFaces: List<FaceEnrollment>,
        isLiveStream: Boolean,
        pipelineStartNs: Long = System.nanoTime(),
        preprocessMs: Float = 0f,
        faceBitmapSupplier: (() -> Bitmap?)? = null,
    ): InferenceFrameResult {
        return when (activeRuntime) {
            ModelRuntimeType.LITERT -> liteRtEngine.runPreparedInference(
                prepared = prepared,
                activeTask = activeTask,
                settings = settings,
                lineConfig = lineConfig,
                zoneConfig = zoneConfig,
                enrolledFaces = enrolledFaces,
                isLiveStream = isLiveStream,
                pipelineStartNs = pipelineStartNs,
                preprocessMs = preprocessMs,
                faceBitmapSupplier = faceBitmapSupplier,
            )
            ModelRuntimeType.ONNX_RUNTIME -> onnxEngine.runPreparedInference(
                prepared = prepared,
                activeTask = activeTask,
                settings = settings,
                lineConfig = lineConfig,
                zoneConfig = zoneConfig,
                enrolledFaces = enrolledFaces,
                isLiveStream = isLiveStream,
                pipelineStartNs = pipelineStartNs,
                preprocessMs = preprocessMs,
                faceBitmapSupplier = faceBitmapSupplier,
            )
        }
    }

    fun release() {
        liteRtEngine.release()
        onnxEngine.release()
    }
}
