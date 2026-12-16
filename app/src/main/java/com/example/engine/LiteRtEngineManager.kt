package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.example.model.AnalyticsSnapshot
import com.example.model.ExecutionProviderOption
import com.example.model.FaceEnrollment
import com.example.model.LineCrossingConfig
import com.example.model.ModelManifest
import com.example.model.ModelRuntimeType
import com.example.model.OnnxModelMetadata
import com.example.model.RuntimeSettings
import com.example.model.TensorSpec
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import java.io.File

/**
 * LiteRT 2.3.0 (`CompiledModel`) engine for `.tflite` models.
 *
 * Strictly confined to the ViewModel's single-thread inference executor (`mv-ort-infer`) for
 * creation, warm-up, buffer access, inference, and closing—satisfying LiteRT's single-thread
 * mandate while delivering real OpenCL/OpenGL GPU FP16, NPU, and XNNPACK NEON weight-cached CPU
 * execution.
 */
class LiteRtEngineManager(
    context: Context,
    private val tracker: VisionTrackerAndAnalytics,
) {
    private val appContext = context.applicationContext
    private val gpuCacheDir = File(appContext.codeCacheDir, "litert_gpu_cache").apply { mkdirs() }
    private val xnnCacheDir = File(appContext.codeCacheDir, "litert_xnnpack_cache").apply { mkdirs() }

    private val environment: Environment by lazy { Environment.create(appContext) }

    private var activeModel: CompiledModel? = null
    private var activeInputs: List<TensorBuffer> = emptyList()
    private var activeOutputs: List<TensorBuffer> = emptyList()
    @Volatile
    private var activeMetadata: OnnxModelMetadata? = null

    private val frameTimestampsMs = ArrayDeque<Long>()

    fun getCurrentMetadata(): OnnxModelMetadata? = activeMetadata

    fun hasLoadedModel(): Boolean = activeModel != null && activeMetadata != null

    fun getAvailableProvidersSummary(): List<String> = runCatching {
        val accels = environment.getAvailableAccelerators()
        val list = ArrayList<String>(4)
        if (Accelerator.GPU in accels) list.add("LiteRT GPU")
        if (Accelerator.NPU in accels) list.add("LiteRT NPU")
        if (Accelerator.CPU in accels) list.add("LiteRT XNNPACK")
        list
    }.getOrDefault(emptyList())

    fun hotSwapModel(
        modelId: String,
        modelFile: File,
        manifest: ModelManifest?,
        labelsFromTxt: List<String>,
        settings: RuntimeSettings,
    ): Result<OnnxModelMetadata> {
        if (!modelFile.exists() || modelFile.length() <= 16L) {
            return Result.failure(IllegalArgumentException("TFLite file missing or empty: ${modelFile.name}"))
        }

        return runCatching {
            val inspection = TfliteFlatBufferInspector.inspect(modelFile)
            val inputSpecs = inspection.inputs
            val outputSpecs = inspection.outputs
            val primaryInput = inputSpecs.firstOrNull()
                ?: throw IllegalStateException("TFLite model exposes no input tensors.")
            if (outputSpecs.isEmpty()) {
                throw IllegalStateException("TFLite model exposes no output tensors.")
            }

            val shape = primaryInput.shape
            val isNchw = resolveIsNchwLayout(shape, manifest?.layout)

            val rawH = if (shape.size == 4) (if (isNchw) shape[2] else shape[1]) else 640L
            val rawW = if (shape.size == 4) (if (isNchw) shape[3] else shape[2]) else 640L
            val inputWidth = rawW.toInt().takeIf { it in 32..2048 } ?: manifest?.inputWidth ?: 640
            val inputHeight = rawH.toInt().takeIf { it in 32..2048 } ?: manifest?.inputHeight ?: 640

            val isFloatInput = primaryInput.dataType == "FLOAT"
            val isFloat16Input = primaryInput.dataType == "FLOAT16"
            val isSignedInt8Input = primaryInput.dataType == "INT8"
            val precisionLabel = manifest?.precision ?: detectPrecision(
                fileName = modelFile.name,
                input = primaryInput,
                outputs = outputSpecs,
            )

            val taskMode = resolveTaskMode(
                manifestTask = manifest?.task ?: inspection.embeddedTask,
                fileName = modelFile.name,
                outputs = outputSpecs,
            )
            val labels = when {
                manifest != null && manifest.labels.isNotEmpty() -> manifest.labels
                labelsFromTxt.isNotEmpty() -> labelsFromTxt
                inspection.embeddedLabels.isNotEmpty() -> inspection.embeddedLabels
                else -> emptyList()
            }

            val manifestValid = manifest != null || inspection.embeddedLabels.isNotEmpty()
            val manifestStatusText = when {
                manifest != null -> "LiteRT Manifest Valid"
                inspection.embeddedLabels.isNotEmpty() -> "TFLite Metadata (${inspection.embeddedLabels.size} classes)"
                else -> "FlatBuffer Auto-Inspected"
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
                else -> outputSpecs.first().formattedShape()
            }

            val compiled = createAcceleratedModel(
                modelFile = modelFile,
                settings = settings,
                isQuantized = !isFloatInput || precisionLabel.equals("INT8", ignoreCase = true),
            )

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
                isSignedInt8Input = isSignedInt8Input,
                inputQuantScale = primaryInput.quantScale,
                inputQuantZeroPoint = primaryInput.quantZeroPoint,
                bgrOrder = manifest?.bgrOrder ?: false,
                normalizeMean = normMean,
                normalizeStd = normStd,
                decoderHint = manifest?.decoder ?: "auto",
                acceleratorLabel = compiled.acceleratorLabel,
                runtimeType = ModelRuntimeType.LITERT,
                manifestValid = manifestValid,
                manifestStatusText = manifestStatusText,
                labels = labels,
                fileSizeBytes = modelFile.length(),
                inputSpecs = inputSpecs,
                outputSpecs = outputSpecs,
                summarySubtext = "${taskMode.title}, $classCountText",
            )

            closeActiveResources()
            activeModel = compiled.model
            activeInputs = compiled.inputs
            activeOutputs = compiled.outputs
            activeMetadata = metadata
            tracker.resetAnalytics()
            frameTimestampsMs.clear()
            metadata
        }
    }

    private data class CompiledLiteRtBundle(
        val model: CompiledModel,
        val inputs: List<TensorBuffer>,
        val outputs: List<TensorBuffer>,
        val acceleratorLabel: String,
    )

    private enum class LiteRtPlanType {
        GPU_PURE,
        GPU_HYBRID,
        GPU_HYBRID_SAFE,
        NPU_PURE,
        NPU_HYBRID,
        CPU_XNNPACK,
    }

    private data class LiteRtPlan(
        val type: LiteRtPlanType,
        val label: String,
    )

    private fun createAcceleratedModel(
        modelFile: File,
        settings: RuntimeSettings,
        isQuantized: Boolean,
    ): CompiledLiteRtBundle {
        val threads = settings.numThreads.coerceIn(1, 8)
        val available = runCatching { environment.getAvailableAccelerators() }.getOrDefault(setOf(Accelerator.CPU))
        val hasGpu = Accelerator.GPU in available
        val hasNpu = Accelerator.NPU in available

        val plans = ArrayList<LiteRtPlan>(6)
        when (settings.executionProvider) {
            ExecutionProviderOption.AUTO -> {
                if (isQuantized) {
                    // Quantized INT8 graphs run fastest on NPU or XNNPACK sdot; avoid GPU FP16 dequant overhead in AUTO.
                    if (hasNpu) {
                        plans.add(LiteRtPlan(LiteRtPlanType.NPU_HYBRID, "LiteRT NPU + CPU"))
                    }
                    plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT XNNPACK (${threads}T)"))
                } else {
                    if (hasGpu) {
                        plans.add(LiteRtPlan(LiteRtPlanType.GPU_PURE, "LiteRT GPU FP16"))
                        plans.add(LiteRtPlan(LiteRtPlanType.GPU_HYBRID, "LiteRT GPU+CPU FP16"))
                        plans.add(LiteRtPlan(LiteRtPlanType.GPU_HYBRID_SAFE, "LiteRT GPU+CPU"))
                    }
                    if (hasNpu) {
                        plans.add(LiteRtPlan(LiteRtPlanType.NPU_HYBRID, "LiteRT NPU + CPU"))
                    }
                    plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT XNNPACK (${threads}T)"))
                }
            }

            ExecutionProviderOption.GPU -> {
                if (hasGpu) {
                    plans.add(LiteRtPlan(LiteRtPlanType.GPU_PURE, "LiteRT GPU FP16"))
                    plans.add(LiteRtPlan(LiteRtPlanType.GPU_HYBRID, "LiteRT GPU+CPU FP16"))
                    plans.add(LiteRtPlan(LiteRtPlanType.GPU_HYBRID_SAFE, "LiteRT GPU+CPU"))
                }
                plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT XNNPACK (GPU Fallback)"))
            }

            ExecutionProviderOption.NPU -> {
                if (hasNpu) {
                    plans.add(LiteRtPlan(LiteRtPlanType.NPU_PURE, "LiteRT NPU Delegate"))
                    plans.add(LiteRtPlan(LiteRtPlanType.NPU_HYBRID, "LiteRT NPU + CPU"))
                }
                if (hasGpu && !isQuantized) {
                    plans.add(LiteRtPlan(LiteRtPlanType.GPU_HYBRID, "LiteRT GPU FP16 (NPU Fallback)"))
                }
                plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT XNNPACK (NPU Fallback)"))
            }

            ExecutionProviderOption.XNNPACK -> {
                plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT XNNPACK (${threads}T)"))
            }

            ExecutionProviderOption.CPU -> {
                plans.add(LiteRtPlan(LiteRtPlanType.CPU_XNNPACK, "LiteRT CPU (${threads}T)"))
            }
        }

        val cacheKey = "${modelFile.name}_${modelFile.length()}_${modelFile.lastModified()}"
        var lastError: Throwable? = null
        for (plan in plans) {
            try {
                return compileAndWarmUp(modelFile, plan, threads, cacheKey, useXnnpackCache = settings.executionProvider != ExecutionProviderOption.CPU)
            } catch (t: Throwable) {
                Log.w(TAG, "LiteRT plan ${plan.label} failed for ${modelFile.name}: ${t.message}")
                lastError = t
            }
        }
        throw lastError ?: IllegalStateException("Unable to initialize LiteRT CompiledModel.")
    }

    private fun compileAndWarmUp(
        modelFile: File,
        plan: LiteRtPlan,
        threads: Int,
        cacheKey: String,
        useXnnpackCache: Boolean,
    ): CompiledLiteRtBundle {
        val options = when (plan.type) {
            LiteRtPlanType.GPU_PURE -> CompiledModel.Options(Accelerator.GPU)
            LiteRtPlanType.GPU_HYBRID,
            LiteRtPlanType.GPU_HYBRID_SAFE -> CompiledModel.Options(Accelerator.GPU, Accelerator.CPU)
            LiteRtPlanType.NPU_PURE -> CompiledModel.Options(Accelerator.NPU)
            LiteRtPlanType.NPU_HYBRID -> CompiledModel.Options(Accelerator.NPU, Accelerator.CPU)
            LiteRtPlanType.CPU_XNNPACK -> CompiledModel.Options(Accelerator.CPU)
        }

        if (plan.type == LiteRtPlanType.GPU_PURE || plan.type == LiteRtPlanType.GPU_HYBRID) {
            options.gpuOptions = CompiledModel.GpuOptions(
                constantTensorSharing = true,
                precision = CompiledModel.GpuOptions.Precision.FP16,
                serializationDir = gpuCacheDir.absolutePath,
                modelCacheKey = cacheKey,
                serializeProgramCache = true,
                priority = CompiledModel.GpuOptions.Priority.HIGH,
            )
        } else if (plan.type == LiteRtPlanType.GPU_HYBRID_SAFE) {
            options.gpuOptions = CompiledModel.GpuOptions(
                precision = CompiledModel.GpuOptions.Precision.FP16,
            )
        }

        val weightCachePath = if (useXnnpackCache) {
            File(xnnCacheDir, "${cacheKey}_t$threads.xnnpack_cache").absolutePath
        } else {
            null
        }
        options.cpuOptions = CompiledModel.CpuOptions(
            numThreads = threads,
            xnnPackFlags = if (useXnnpackCache) 0x23 else 0x0,
            xnnPackWeightCachePath = weightCachePath,
        )

        val model = CompiledModel.create(modelFile.absolutePath, options, environment)
        var inputs: List<TensorBuffer> = emptyList()
        var outputs: List<TensorBuffer> = emptyList()
        try {
            inputs = model.createInputBuffers()
            outputs = model.createOutputBuffers()
            // Warm up once so GPU shader compilation happens during model load, not on frame #1
            model.run(inputs, outputs)
            outputs.firstOrNull()?.let { firstOut ->
                runCatching { firstOut.readFloat() }.onFailure {
                    runCatching { firstOut.readInt8() }
                }
            }
            return CompiledLiteRtBundle(
                model = model,
                inputs = inputs,
                outputs = outputs,
                acceleratorLabel = plan.label,
            )
        } catch (t: Throwable) {
            (inputs + outputs).forEach { buf -> runCatching { buf.close() } }
            runCatching { model.close() }
            throw t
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
        val meta = activeMetadata ?: return InferenceFrameResult(
            detections = emptyList(),
            analytics = AnalyticsSnapshot(),
            latencyMs = 0f,
            fps = 0,
            errorMessage = "No LiteRT model loaded.",
        )

        val prepStartNs = System.nanoTime()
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
        val prepMs = (System.nanoTime() - prepStartNs) / 1_000_000f

        return runPreparedInference(
            prepared = prepared,
            activeTask = activeTask,
            settings = settings,
            lineConfig = lineConfig,
            zoneConfig = zoneConfig,
            enrolledFaces = enrolledFaces,
            isLiveStream = isLiveStream,
            pipelineStartNs = prepStartNs,
            preprocessMs = prepMs,
            faceBitmapSupplier = { bitmap },
        )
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
        val model = activeModel
        val meta = activeMetadata
        val inputs = activeInputs
        val outputs = activeOutputs
        if (model == null || meta == null || inputs.isEmpty() || outputs.isEmpty()) {
            return InferenceFrameResult(
                detections = emptyList(),
                analytics = AnalyticsSnapshot(),
                latencyMs = 0f,
                fps = 0,
                errorMessage = "No LiteRT model loaded.",
            )
        }

        return try {
            val inferStartNs = System.nanoTime()
            when (prepared) {
                is PreparedTensorData.FloatTensorData -> inputs[0].writeFloat(prepared.array)
                is PreparedTensorData.ByteTensorData -> inputs[0].writeInt8(prepared.array)
                is PreparedTensorData.HalfTensorData -> {
                    throw IllegalStateException("LiteRT CompiledModel requires FLOAT32 or INT8/UINT8 input tensor.")
                }
            }
            model.run(inputs, outputs)
            val rawTensors = TaskOutputDecoders.extractLiteRtTensors(outputs, meta.outputSpecs)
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
                includeTrajectories = settings.showTrajectories,
                computeStaticSummary = !isLiveStream,
            )
            val decodeMs = (System.nanoTime() - decodeStartNs) / 1_000_000f
            val totalMs = (System.nanoTime() - pipelineStartNs) / 1_000_000f
            val fps = recordFrameAndGetFps(nowMs)

            InferenceFrameResult(
                detections = trackedDetections,
                analytics = analytics,
                latencyMs = totalMs,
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
                errorMessage = "LiteRT error: ${t.message ?: t.javaClass.simpleName}",
            )
        }
    }

    fun release() {
        closeActiveResources()
        activeMetadata = null
    }

    private fun closeActiveResources() {
        val prevInputs = activeInputs
        val prevOutputs = activeOutputs
        val prevModel = activeModel
        activeInputs = emptyList()
        activeOutputs = emptyList()
        activeModel = null
        (prevInputs + prevOutputs).forEach { buf -> runCatching { buf.close() } }
        runCatching { prevModel?.close() }
    }

    private fun recordFrameAndGetFps(nowMs: Long): Int {
        frameTimestampsMs.addLast(nowMs)
        while (frameTimestampsMs.isNotEmpty() && nowMs - frameTimestampsMs.first() > 1000L) {
            frameTimestampsMs.removeFirst()
        }
        return frameTimestampsMs.size
    }

    private fun detectPrecision(
        fileName: String,
        input: TensorSpec,
        outputs: List<TensorSpec>,
    ): String {
        val lower = fileName.lowercase()
        return when {
            input.dataType == "INT8" || input.dataType == "UINT8" || lower.contains("int8") -> "INT8"
            lower.contains("fp16") || lower.contains("float16") || outputs.any { it.dataType == "FLOAT16" } -> "FP16"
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

    companion object {
        private const val TAG = "LiteRtEngineManager"

        /**
         * Resolves NCHW vs NHWC giving precedence to unambiguous 4D FlatBuffer channel positions
         * (e.g. `[1, 3, 416, 416]` from `litert-torch` vs `[1, 416, 416, 3]` from `onnx2tf`),
         * so stale or mismatched `.json` manifests cannot corrupt tensor preprocessing.
         */
        internal fun resolveIsNchwLayout(
            shape: LongArray,
            manifestLayout: String?,
            defaultNchw: Boolean = false,
        ): Boolean {
            if (shape.size == 4) {
                val dim1IsChannels = shape[1] == 3L || shape[1] == 1L
                val dim3IsChannels = shape[3] == 3L || shape[3] == 1L
                if (dim1IsChannels && !dim3IsChannels) return true
                if (dim3IsChannels && !dim1IsChannels) return false
            }
            return when {
                manifestLayout?.equals("NCHW", ignoreCase = true) == true -> true
                manifestLayout?.equals("NHWC", ignoreCase = true) == true -> false
                shape.size == 4 && (shape[1] == 3L || shape[1] == 1L) -> true
                else -> defaultNchw
            }
        }
    }
}
