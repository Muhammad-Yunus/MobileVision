package com.example.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.graphics.Bitmap
import android.os.Build
import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.ExecutionProviderOption
import com.example.model.FaceEnrollment
import com.example.model.LineCrossingConfig
import com.example.model.ModelManifest
import com.example.model.OnnxModelMetadata
import com.example.model.RuntimeSettings
import com.example.model.TensorSpec
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import java.io.File
import java.util.EnumSet
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

data class InferenceFrameResult(
    val detections: List<DetectionResult>,
    val analytics: AnalyticsSnapshot,
    val latencyMs: Float,
    val preprocessMs: Float = 0f,
    val inferMs: Float = 0f,
    val decodeMs: Float = 0f,
    val fps: Int,
    val topClassification: String? = null,
    val errorMessage: String? = null,
)

class OnnxEngineManager(
    private val tracker: VisionTrackerAndAnalytics = VisionTrackerAndAnalytics(),
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionLock = ReentrantReadWriteLock()
    private var activeSession: OrtSession? = null
    private var activeMetadata: OnnxModelMetadata? = null

    private val frameTimestampsMs = ArrayDeque<Long>()

    fun getCurrentMetadata(): OnnxModelMetadata? = sessionLock.read { activeMetadata }

    fun hasLoadedModel(): Boolean = sessionLock.read { activeSession != null && activeMetadata != null }

    fun getAvailableProvidersSummary(): List<String> = runCatching {
        OrtEnvironment.getAvailableProviders().map { provider ->
            when (provider) {
                OrtProvider.NNAPI -> "NNAPI"
                OrtProvider.XNNPACK -> "XNNPACK"
                OrtProvider.QNN -> "QNN"
                OrtProvider.CPU -> "CPU"
                else -> provider.name
            }
        }
    }.getOrDefault(listOf("CPU"))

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
        if (!modelFile.exists() || modelFile.length() == 0L) {
            return Result.failure(IllegalArgumentException("ONNX file missing or empty: ${modelFile.name}"))
        }

        return runCatching {
            val (newSession, acceleratorLabel) = createAcceleratedSession(
                modelPath = modelFile.absolutePath,
                settings = settings,
            )

            try {
                val inputSpecs = newSession.inputInfo.mapNotNull { (name, nodeInfo) ->
                    val ti = nodeInfo.info as? TensorInfo ?: return@mapNotNull null
                    TensorSpec(name = name, shape = ti.shape, dataType = ti.type.name)
                }
                val outputSpecs = newSession.outputInfo.mapNotNull { (name, nodeInfo) ->
                    val ti = nodeInfo.info as? TensorInfo ?: return@mapNotNull null
                    TensorSpec(name = name, shape = ti.shape, dataType = ti.type.name)
                }

                val primaryInput = inputSpecs.firstOrNull()
                    ?: throw IllegalStateException("Model exposes no tensor inputs.")
                if (outputSpecs.isEmpty()) {
                    throw IllegalStateException("Model exposes no tensor outputs.")
                }

                val shape = primaryInput.shape
                val isNchw = when {
                    manifest?.layout?.equals("NHWC", ignoreCase = true) == true -> false
                    manifest?.layout?.equals("NCHW", ignoreCase = true) == true -> true
                    shape.size == 4 && (shape[1] == 3L || shape[1] == 1L) -> true
                    shape.size == 4 && (shape[3] == 3L || shape[3] == 1L) -> false
                    else -> true
                }

                val rawH = if (shape.size == 4) (if (isNchw) shape[2] else shape[1]) else 640L
                val rawW = if (shape.size == 4) (if (isNchw) shape[3] else shape[2]) else 640L

                val inputWidth = (manifest?.inputWidth ?: rawW.toInt().takeIf { it in 32..2048 } ?: 640)
                val inputHeight = (manifest?.inputHeight ?: rawH.toInt().takeIf { it in 32..2048 } ?: 640)

                val customMeta = runCatching { newSession.metadata?.customMetadata }.getOrNull().orEmpty()
                val embeddedLabels = parseEmbeddedNames(customMeta["names"])
                val embeddedTask = customMeta["task"]

                val isFloat16Input = primaryInput.dataType == OnnxJavaType.FLOAT16.name
                val isFloatInput = primaryInput.dataType == OnnxJavaType.FLOAT.name
                val precisionLabel = manifest?.precision ?: detectPrecisionFromOutputs(modelFile.name, primaryInput, outputSpecs)
                val taskMode = resolveTaskMode(manifest?.task ?: embeddedTask, modelFile.name, outputSpecs)
                val labels = when {
                    manifest != null && manifest.labels.isNotEmpty() -> manifest.labels
                    labelsFromTxt.isNotEmpty() -> labelsFromTxt
                    embeddedLabels.isNotEmpty() -> embeddedLabels
                    else -> emptyList()
                }

                val manifestValid = manifest != null || embeddedLabels.isNotEmpty()
                val manifestStatusText = when {
                    manifest != null -> "ONNX Manifest Valid"
                    embeddedLabels.isNotEmpty() -> "ONNX Metadata (${embeddedLabels.size} classes)"
                    else -> "Auto-Inspected (No Manifest)"
                }

                val layoutTag = if (isNchw) "NCHW" else "NHWC"
                val shapeText = if (shape.size == 4) {
                    if (isNchw) "1x3x${inputHeight}x$inputWidth $layoutTag" else "1x${inputHeight}x${inputWidth}x3 $layoutTag"
                } else {
                    "${primaryInput.formattedShape()} $layoutTag"
                }

                val normMean = manifest?.normalizeMean?.takeIf { it.size == 3 }?.toFloatArray()
                    ?: floatArrayOf(0f, 0f, 0f)
                val normStd = manifest?.normalizeStd?.takeIf { it.size == 3 }?.toFloatArray()
                    ?: floatArrayOf(255f, 255f, 255f)

                val classCountText = when {
                    labels.isNotEmpty() && labels.size <= 4 -> "${labels.size} classes (${labels.joinToString(", ")})"
                    labels.isNotEmpty() -> "${labels.size} classes"
                    else -> "${outputSpecs.first().formattedShape()}"
                }
                val metadata = OnnxModelMetadata(
                    id = modelId,
                    fileName = modelFile.name,
                    filePath = modelFile.absolutePath,
                    precisionLabel = precisionLabel,
                    taskMode = taskMode,
                    inputTensorName = primaryInput.name,
                    inputTensorShapeText = shapeText,
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    isNchw = isNchw,
                    isFloatInput = isFloatInput,
                    isFloat16Input = isFloat16Input,
                    bgrOrder = manifest?.bgrOrder ?: false,
                    normalizeMean = normMean,
                    normalizeStd = normStd,
                    decoderHint = manifest?.decoder ?: "auto",
                    acceleratorLabel = acceleratorLabel,
                    manifestValid = manifestValid,
                    manifestStatusText = manifestStatusText,
                    labels = labels,
                    fileSizeBytes = modelFile.length(),
                    inputSpecs = inputSpecs,
                    outputSpecs = outputSpecs,
                    summarySubtext = "${taskMode.title}, $classCountText",
                )

                val previousSession: OrtSession?
                sessionLock.write {
                    previousSession = activeSession
                    activeSession = newSession
                    activeMetadata = metadata
                    tracker.resetAnalytics()
                    frameTimestampsMs.clear()
                }
                previousSession?.close()
                metadata
            } catch (t: Throwable) {
                newSession.close()
                throw t
            }
        }
    }

    /**
     * Creates an [OrtSession] configured with real hardware/SIMD execution providers and safe
     * cascading fallbacks (in case a vendor NNAPI HAL rejects specific graph operators at session
     * creation time).
     */
    private enum class EpBackend {
        QNN_XNNPACK,
        NNAPI_FP16_XNNPACK,
        NNAPI_FP16,
        NNAPI_BASIC,
        XNNPACK,
        CPU,
    }

    private data class EpPlan(
        val backend: EpBackend,
        val label: String,
        val useXnnpackThreadTuning: Boolean,
    )

    private fun createAcceleratedSession(
        modelPath: String,
        settings: RuntimeSettings,
    ): Pair<OrtSession, String> {
        val threads = settings.numThreads.coerceIn(1, 8)
        val available = runCatching { OrtEnvironment.getAvailableProviders() }.getOrNull().orEmpty()
        val hasNnapi = OrtProvider.NNAPI in available && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1
        val hasFp16Nnapi = hasNnapi && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
        val hasXnnpack = OrtProvider.XNNPACK in available
        val hasQnn = OrtProvider.QNN in available

        val plans = ArrayList<EpPlan>(6)
        when (settings.executionProvider) {
            ExecutionProviderOption.AUTO -> {
                if (hasQnn) {
                    plans.add(EpPlan(EpBackend.QNN_XNNPACK, "ORT QNN HTP + XNNPACK", hasXnnpack))
                }
                if (hasFp16Nnapi && hasXnnpack) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16_XNNPACK, "ORT NNAPI FP16 + XNNPACK", true))
                }
                if (hasFp16Nnapi) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16, "ORT NNAPI FP16", false))
                }
                if (hasXnnpack) {
                    plans.add(EpPlan(EpBackend.XNNPACK, "ORT XNNPACK (${threads}T SIMD)", true))
                }
                plans.add(EpPlan(EpBackend.CPU, "ORT CPU (${threads}T)", false))
            }

            ExecutionProviderOption.GPU -> {
                // ONNX Runtime Mobile has no Android OpenCL/Vulkan GPU EP; try NNAPI GPU/NPU then XNNPACK
                if (hasFp16Nnapi && hasXnnpack) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16_XNNPACK, "ORT NNAPI FP16 + XNNPACK", true))
                }
                if (hasFp16Nnapi) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16, "ORT NNAPI FP16", false))
                }
                if (hasXnnpack) {
                    plans.add(EpPlan(EpBackend.XNNPACK, "ORT XNNPACK (${threads}T • Use .tflite for GPU)", true))
                }
                plans.add(EpPlan(EpBackend.CPU, "ORT CPU (${threads}T)", false))
            }

            ExecutionProviderOption.NPU -> {
                if (hasQnn) {
                    plans.add(EpPlan(EpBackend.QNN_XNNPACK, "ORT QNN HTP + XNNPACK", hasXnnpack))
                }
                if (hasFp16Nnapi && hasXnnpack) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16_XNNPACK, "ORT NNAPI FP16 + XNNPACK", true))
                }
                if (hasFp16Nnapi) {
                    plans.add(EpPlan(EpBackend.NNAPI_FP16, "ORT NNAPI FP16", false))
                }
                if (hasNnapi) {
                    plans.add(EpPlan(EpBackend.NNAPI_BASIC, "ORT NNAPI", false))
                }
                if (hasXnnpack) {
                    plans.add(EpPlan(EpBackend.XNNPACK, "ORT XNNPACK (NPU Fallback)", true))
                }
                plans.add(EpPlan(EpBackend.CPU, "ORT CPU (NPU Fallback)", false))
            }

            ExecutionProviderOption.XNNPACK -> {
                if (hasXnnpack) {
                    plans.add(EpPlan(EpBackend.XNNPACK, "ORT XNNPACK (${threads}T SIMD)", true))
                }
                plans.add(EpPlan(EpBackend.CPU, "ORT CPU (${threads}T)", false))
            }

            ExecutionProviderOption.CPU -> {
                plans.add(EpPlan(EpBackend.CPU, "ORT CPU (${threads}T)", false))
            }
        }

        var lastError: Throwable? = null
        for (plan in plans) {
            try {
                val session = createSessionForPlan(modelPath, plan, threads, hasXnnpack)
                return session to plan.label
            } catch (t: Throwable) {
                lastError = t
            }
        }
        throw lastError ?: IllegalStateException("Unable to initialize ONNX Runtime session.")
    }

    private fun createSessionForPlan(
        modelPath: String,
        plan: EpPlan,
        threads: Int,
        hasXnnpack: Boolean,
    ): OrtSession {
        return buildBaseSessionOptions(
            threads = threads,
            useXnnpackThreadPool = plan.useXnnpackThreadTuning,
        ).use { options ->
            when (plan.backend) {
                EpBackend.QNN_XNNPACK -> {
                    options.addQnn(mapOf("backend_path" to "libQnnHtp.so", "htp_performance_mode" to "burst"))
                    if (hasXnnpack) {
                        options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                    }
                }
                EpBackend.NNAPI_FP16_XNNPACK -> {
                    options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                    options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                EpBackend.NNAPI_FP16 -> {
                    options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                }
                EpBackend.NNAPI_BASIC -> {
                    options.addNnapi()
                }
                EpBackend.XNNPACK -> {
                    options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                EpBackend.CPU -> Unit
            }
            env.createSession(modelPath, options)
        }
    }

    private fun buildBaseSessionOptions(
        threads: Int,
        useXnnpackThreadPool: Boolean,
    ): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setInterOpNumThreads(1)
            setMemoryPatternOptimization(true)
            setCPUArenaAllocator(true)
            addConfigEntry("session.set_denormal_as_zero", "1")
            addConfigEntry("session.dynamic_block_base", "4")
            if (useXnnpackThreadPool) {
                // Sleep idle ORT workers instead of spinning while keeping multi-threaded execution
                // for non-XNNPACK YOLO ops (SiLU/Sigmoid/Mul/Concat/Split/Resize)
                addConfigEntry("session.intra_op.allow_spinning", "0")
                setIntraOpNumThreads(threads)
            } else {
                setIntraOpNumThreads(threads)
            }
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
        val meta = sessionLock.read { activeMetadata }
            ?: return InferenceFrameResult(
                detections = emptyList(),
                analytics = AnalyticsSnapshot(),
                latencyMs = 0f,
                fps = 0,
                errorMessage = "No ONNX model loaded. Load a .onnx file in Models tab.",
            )

        val startNs = System.nanoTime()
        val prepared = TensorPreprocessor.prepare(
            bitmap = bitmap,
            targetWidth = meta.inputWidth,
            targetHeight = meta.inputHeight,
            isNchw = meta.isNchw,
            isFloatInput = meta.isFloatInput,
            isFloat16Input = meta.isFloat16Input,
            isSignedInt8Input = meta.isSignedInt8Input,
            quantScale = meta.inputQuantScale,
            quantZeroPoint = meta.inputQuantZeroPoint,
            bgrOrder = meta.bgrOrder,
            mean = meta.normalizeMean,
            std = meta.normalizeStd,
        )
        val prepMs = (System.nanoTime() - startNs) / 1_000_000f
        return runPreparedInference(
            prepared = prepared,
            activeTask = activeTask,
            settings = settings,
            lineConfig = lineConfig,
            zoneConfig = zoneConfig,
            enrolledFaces = enrolledFaces,
            isLiveStream = isLiveStream,
            pipelineStartNs = startNs,
            preprocessMs = prepMs,
            faceBitmapSupplier = { bitmap },
        )
    }

    /**
     * Executes ONNX Runtime directly against a pre-packed [PreparedTensorData] from Stage 1
     * without creating or touching any Android [Bitmap] on live frames (unless needed on-demand
     * for Face Recognition appearance signature crops).
     */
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
        return sessionLock.read {
            val session = activeSession
            val meta = activeMetadata
            if (session == null || meta == null) {
                return@read InferenceFrameResult(
                    detections = emptyList(),
                    analytics = AnalyticsSnapshot(),
                    latencyMs = 0f,
                    fps = 0,
                    errorMessage = "No ONNX model loaded. Load a .onnx or .tflite file in Models tab.",
                )
            }

            try {
                val inferStartNs = System.nanoTime()
                val inputTensor = when (prepared) {
                    is PreparedTensorData.FloatTensorData ->
                        OnnxTensor.createTensor(env, prepared.buffer, prepared.shape)
                    is PreparedTensorData.HalfTensorData ->
                        OnnxTensor.createTensor(env, prepared.buffer, prepared.shape, OnnxJavaType.FLOAT16)
                    is PreparedTensorData.ByteTensorData ->
                        OnnxTensor.createTensor(env, prepared.buffer, prepared.shape, OnnxJavaType.UINT8)
                }

                val rawTensors = inputTensor.use { tensor ->
                    session.run(mapOf(meta.inputTensorName to tensor)).use { ortResult ->
                        TaskOutputDecoders.extractTensors(ortResult)
                    }
                }
                val inferMs = (System.nanoTime() - inferStartNs) / 1_000_000f

                val decodeStartNs = System.nanoTime()
                val decoded = TaskOutputDecoders.decode(
                    tensors = rawTensors,
                    metadata = meta,
                    activeTask = activeTask,
                    transform = prepared.transform,
                    confThreshold = settings.confidenceThreshold,
                    iouThreshold = settings.iouThreshold,
                    enrolledFaces = enrolledFaces,
                )

                // Materialize crop bitmap only if Face Recognition has detections lacking ONNX embeddings
                val faceEnriched = if (activeTask == VisionTaskMode.FACE_RECOGNITION &&
                    decoded.detections.any { it.embedding == null }
                ) {
                    val lazyBmp = faceBitmapSupplier?.invoke()
                    if (lazyBmp != null) {
                        decoded.detections.map { det ->
                            if (det.embedding != null) {
                                det
                            } else {
                                val sig = TensorPreprocessor.extractAppearanceSignature(lazyBmp, det.box)
                                val match = TaskOutputDecoders.matchEmbedding(sig, enrolledFaces, minSimilarity = 0.72f)
                                det.copy(
                                    matchedFaceName = match?.first,
                                    matchedFaceScore = match?.second,
                                    isEnrolledFace = match != null,
                                    embedding = sig,
                                )
                            }
                        }
                    } else {
                        decoded.detections
                    }
                } else {
                    decoded.detections
                }

                val useTracking = isLiveStream && (
                    activeTask == VisionTaskMode.TRACKING ||
                        activeTask == VisionTaskMode.LINE_CROSSING ||
                        activeTask == VisionTaskMode.FACE_RECOGNITION ||
                        lineConfig.enabled ||
                        zoneConfig.enabled
                    )
                val nowMs = System.currentTimeMillis()
                val (trackedDetections, analytics) = tracker.processFrame(
                    rawDetections = faceEnriched,
                    lineConfig = lineConfig,
                    zoneConfig = zoneConfig,
                    nowMs = nowMs,
                    enableTracking = useTracking,
                )
                val decodeMs = (System.nanoTime() - decodeStartNs) / 1_000_000f

                val elapsedMs = (System.nanoTime() - pipelineStartNs) / 1_000_000f
                val fps = recordFrameAndGetFps(nowMs)

                InferenceFrameResult(
                    detections = trackedDetections,
                    analytics = analytics,
                    latencyMs = elapsedMs,
                    preprocessMs = preprocessMs,
                    inferMs = inferMs,
                    decodeMs = decodeMs,
                    fps = fps,
                    topClassification = decoded.topClassification,
                    errorMessage = null,
                )
            } catch (t: Throwable) {
                InferenceFrameResult(
                    detections = emptyList(),
                    analytics = AnalyticsSnapshot(),
                    latencyMs = 0f,
                    fps = 0,
                    errorMessage = "Inference error: ${t.message ?: t.javaClass.simpleName}",
                )
            }
        }
    }

    fun release() {
        sessionLock.write {
            activeSession?.close()
            activeSession = null
            activeMetadata = null
        }
    }

    private fun recordFrameAndGetFps(nowMs: Long): Int {
        frameTimestampsMs.addLast(nowMs)
        while (frameTimestampsMs.isNotEmpty() && nowMs - frameTimestampsMs.first() > 1000L) {
            frameTimestampsMs.removeFirst()
        }
        return frameTimestampsMs.size
    }

    private fun detectPrecisionFromOutputs(
        fileName: String,
        input: TensorSpec,
        outputs: List<TensorSpec>,
    ): String {
        val lower = fileName.lowercase()
        return when {
            lower.contains("int8") || input.dataType == OnnxJavaType.UINT8.name -> "INT8"
            lower.contains("fp16") || outputs.any { it.dataType == "FLOAT16" } -> "FP16"
            else -> "FP32"
        }
    }

    private fun resolveTaskMode(
        manifestTask: String?,
        fileName: String,
        outputs: List<TensorSpec>,
    ): VisionTaskMode {
        val hint = (manifestTask ?: fileName).lowercase()
        return when {
            hint.contains("pose") -> VisionTaskMode.POSE_ESTIMATION
            hint.contains("face") || hint.contains("arcface") -> VisionTaskMode.FACE_RECOGNITION
            hint.contains("track") -> VisionTaskMode.TRACKING
            hint.contains("cls") || hint.contains("mobilenet") || hint.contains("classify") ->
                VisionTaskMode.CLASSIFICATION
            outputs.size == 1 && outputs[0].shape.size == 2 && outputs[0].shape[1] > 10L ->
                VisionTaskMode.CLASSIFICATION
            else -> VisionTaskMode.OBJECT_DETECTION
        }
    }

    /**
     * Parses Ultralytics ONNX `names` metadata formatted as `{0: 'pill', 1: 'capsule', 2: 'tablet'}`
     * or JSON/list strings into an index-ordered label list.
     */
    private fun parseEmbeddedNames(raw: String?): List<String> {
        if (raw.isNullOrBlank()) return emptyList()
        val indexedRegex = Regex("""(\d+)\s*:\s*['"]([^'"]+)['"]""")
        val matches = indexedRegex.findAll(raw).toList()
        if (matches.isNotEmpty()) {
            val map = sortedMapOf<Int, String>()
            for (m in matches) {
                val idx = m.groupValues[1].toIntOrNull() ?: continue
                val label = m.groupValues[2].trim()
                if (label.isNotEmpty()) map[idx] = label
            }
            if (map.isNotEmpty()) {
                val maxIdx = map.keys.max()
                return List(maxIdx + 1) { i -> map[i] ?: "class_$i" }
            }
        }
        val quotedRegex = Regex("""['"]([^'"]+)['"]""")
        val quoted = quotedRegex.findAll(raw).map { it.groupValues[1].trim() }.filter { it.isNotEmpty() }.toList()
        return quoted
    }
}
