package com.example.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.camera.CameraFrameProcessor
import com.example.camera.ImageDecoderUtil
import com.example.camera.RawCameraFrame
import com.example.data.ModelRepository
import com.example.data.SettingsRepository
import com.example.engine.PreparedTensorData
import com.example.engine.TensorPreprocessor
import com.example.engine.VisionEngineManager
import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.ExecutionProviderOption
import com.example.model.FaceEnrollment
import com.example.model.InferenceMetrics
import com.example.model.InputSourceMode
import com.example.model.LineCrossingConfig
import com.example.model.LineDirectionMode
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.OnnxModelMetadata
import com.example.model.RecentModelEntry
import com.example.model.RuntimeSettings
import com.example.model.VisionOverlayState
import com.example.model.VisionTaskMode
import com.example.model.ZoneDirectionMode
import com.example.model.ZonePolygonConfig
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class VisionUiState(
    val activeModel: OnnxModelMetadata? = null,
    val recentModels: List<RecentModelEntry> = emptyList(),
    val inputSourceMode: InputSourceMode = InputSourceMode.LIVE_CAMERA,
    val activeTaskMode: VisionTaskMode = VisionTaskMode.OBJECT_DETECTION,
    val staticBitmap: Bitmap? = null,
    val staticImageWidth: Int = 0,
    val staticImageHeight: Int = 0,
    val liveFrameWidth: Int = 640,
    val liveFrameHeight: Int = 480,
    val liveThumbnailBitmap: Bitmap? = null,
    val detections: List<DetectionResult> = emptyList(),
    val metrics: InferenceMetrics = InferenceMetrics(),
    val analytics: AnalyticsSnapshot = AnalyticsSnapshot(),
    val lineConfig: LineCrossingConfig = LineCrossingConfig(),
    val zoneConfig: ZonePolygonConfig = ZonePolygonConfig(),
    val cameraLineZoneOverlayEnabled: Boolean = false,
    val showCameraLineZoneSheet: Boolean = false,
    val showAnalyticsLineZoneSheet: Boolean = false,
    val enrolledFaces: List<FaceEnrollment> = emptyList(),
    val settings: RuntimeSettings = RuntimeSettings(),
    val availableProviders: List<String> = emptyList(),
    val isModelLoading: Boolean = false,
    val statusBannerMessage: String? = null,
    val showFaceGallerySheet: Boolean = false,
)

private class PreparedLivePacket(
    val slotIndex: Int,
    val prepared: PreparedTensorData,
    val raw: RawCameraFrame,
    val uprightWidth: Int,
    val uprightHeight: Int,
    val pipelineStartNs: Long,
    val preprocessMs: Float,
)

class VisionViewModel(application: Application) : AndroidViewModel(application) {

    private val modelRepository = ModelRepository(application)
    private val settingsRepository = SettingsRepository(application)
    private val engineManager = VisionEngineManager(application)

    private val preprocessExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "mv-preprocess").apply { priority = Thread.NORM_PRIORITY + 1 }
    }
    private val inferenceExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "mv-ort-infer").apply { priority = Thread.MAX_PRIORITY }
    }
    private val inferenceDispatcher = inferenceExecutor.asCoroutineDispatcher()

    private val _uiState = MutableStateFlow(VisionUiState())
    val uiState: StateFlow<VisionUiState> = _uiState.asStateFlow()

    // Dedicated high-frequency telemetry & overlay flow so per-frame updates NEVER recompose
    // CameraVisionScreen / AnalyticsScreen sliders, chips, or glass containers.
    private val _overlayState = MutableStateFlow(VisionOverlayState())
    val overlayState: StateFlow<VisionOverlayState> = _overlayState.asStateFlow()

    private val pipelineLock = Any()
    private val freeRawFrames = ArrayDeque<RawCameraFrame>(6).apply {
        repeat(6) { addLast(RawCameraFrame()) }
    }
    private var pendingRawFrame: RawCameraFrame? = null
    private var readyPacket: PreparedLivePacket? = null
    private var latestRawForFace: RawCameraFrame? = null
    private var slotInUseByInference: Int = -1
    private var preprocessScheduled: Boolean = false
    private var inferenceScheduled: Boolean = false

    private val frameSequence = AtomicLong(0L)

    @Volatile
    private var analyticsPreviewEnabled: Boolean = false
    private var lastThumbnailUpdateMs: Long = 0L
    private var debouncedStaticJob: Job? = null
    private var settingsPersistJob: Job? = null
    private var threadReloadJob: Job? = null

    val modelsDirectoryPath: String
        get() = modelRepository.modelsDir.absolutePath

    private val preprocessTask = Runnable { runPreprocessLoop() }

    private val inferenceTask = Runnable { runInferenceLoop() }

    private fun runPreprocessLoop() {
        while (true) {
            val raw: RawCameraFrame
            val slotIndex: Int
            val meta: OnnxModelMetadata?
            val stateSnapshot = _uiState.value
            synchronized(pipelineLock) {
                val nextRaw = pendingRawFrame
                pendingRawFrame = null
                meta = engineManager.getCurrentMetadata()
                if (nextRaw == null || stateSnapshot.inputSourceMode != InputSourceMode.LIVE_CAMERA || meta == null) {
                    if (nextRaw != null) freeRawFrames.addLast(nextRaw)
                    preprocessScheduled = false
                    return
                }
                raw = nextRaw
                slotIndex = (0..2).first { s -> s != slotInUseByInference && s != readyPacket?.slotIndex }
            }

            val activeMeta = meta ?: continue
            val startNs = System.nanoTime()
            val prepared = runCatching {
                TensorPreprocessor.prepareFromRawFrame(
                    frame = raw,
                    slotIndex = slotIndex,
                    targetWidth = activeMeta.inputWidth,
                    targetHeight = activeMeta.inputHeight,
                    isNchw = activeMeta.isNchw,
                    isFloatInput = activeMeta.isFloatInput,
                    isFloat16Input = activeMeta.isFloat16Input,
                    isSignedInt8Input = activeMeta.isSignedInt8Input,
                    quantScale = activeMeta.inputQuantScale,
                    quantZeroPoint = activeMeta.inputQuantZeroPoint,
                    bgrOrder = activeMeta.bgrOrder,
                    mean = activeMeta.normalizeMean,
                    std = activeMeta.normalizeStd,
                )
            }.getOrNull()

            if (prepared == null) {
                synchronized(pipelineLock) { freeRawFrames.addLast(raw) }
                continue
            }
            val prepMs = (System.nanoTime() - startNs) / 1_000_000f

            val packet = PreparedLivePacket(
                slotIndex = slotIndex,
                prepared = prepared,
                raw = raw,
                uprightWidth = raw.uprightWidth.coerceAtLeast(1),
                uprightHeight = raw.uprightHeight.coerceAtLeast(1),
                pipelineStartNs = startNs,
                preprocessMs = prepMs,
            )

            synchronized(pipelineLock) {
                val staleReady = readyPacket
                readyPacket = packet
                if (staleReady != null) {
                    freeRawFrames.addLast(staleReady.raw)
                }
                if (!inferenceScheduled) {
                    inferenceScheduled = true
                    inferenceExecutor.execute(inferenceTask)
                }
            }
        }
    }

    private fun runInferenceLoop() {
        while (true) {
            val pkt: PreparedLivePacket
            synchronized(pipelineLock) {
                val next = readyPacket
                readyPacket = null
                if (next == null) {
                    inferenceScheduled = false
                    slotInUseByInference = -1
                    return
                }
                pkt = next
                slotInUseByInference = pkt.slotIndex
            }

            val state = _uiState.value
            if (state.inputSourceMode == InputSourceMode.LIVE_CAMERA && engineManager.hasLoadedModel()) {
                val (effLineConfig, effZoneConfig) = effectiveLineZoneConfigs(state)
                val frameResult = engineManager.runPreparedInference(
                    prepared = pkt.prepared,
                    activeTask = state.activeTaskMode,
                    settings = state.settings,
                    lineConfig = effLineConfig,
                    zoneConfig = effZoneConfig,
                    enrolledFaces = state.enrolledFaces,
                    isLiveStream = true,
                    pipelineStartNs = pkt.pipelineStartNs,
                    preprocessMs = pkt.preprocessMs,
                    faceBitmapSupplier = { CameraFrameProcessor.rawFrameToUprightBitmap(pkt.raw) },
                )

                _overlayState.value = VisionOverlayState(
                    detections = frameResult.detections,
                    analytics = frameResult.analytics,
                    liveFrameWidth = pkt.uprightWidth,
                    liveFrameHeight = pkt.uprightHeight,
                    fps = frameResult.fps,
                    latencyMs = frameResult.latencyMs,
                    preprocessMs = frameResult.preprocessMs,
                    inferMs = frameResult.inferMs,
                    decodeMs = frameResult.decodeMs,
                    detectionCount = frameResult.detections.size,
                    topClassification = frameResult.topClassification,
                )

                if (analyticsPreviewEnabled) {
                    val now = System.currentTimeMillis()
                    if (now - lastThumbnailUpdateMs > 650L) {
                        lastThumbnailUpdateMs = now
                        CameraFrameProcessor.rawFrameToUprightBitmap(pkt.raw)?.let { bmp ->
                            val thumb = Bitmap.createScaledBitmap(bmp, 220, 140, true)
                            if (thumb !== bmp) bmp.recycle()
                            _uiState.update { it.copy(liveThumbnailBitmap = thumb) }
                        }
                    }
                }
            }

            synchronized(pipelineLock) {
                slotInUseByInference = -1
                if (state.activeTaskMode == VisionTaskMode.FACE_RECOGNITION) {
                    latestRawForFace?.let { freeRawFrames.addLast(it) }
                    latestRawForFace = pkt.raw
                } else {
                    latestRawForFace?.let {
                        freeRawFrames.addLast(it)
                        latestRawForFace = null
                    }
                    freeRawFrames.addLast(pkt.raw)
                }
            }
        }
    }

    init {
        initializeEngineAndData()
    }

    private fun initializeEngineAndData() {
        viewModelScope.launch(inferenceDispatcher) {
            val savedSettings = settingsRepository.settingsFlow.first()
            val lastPath = settingsRepository.lastModelPathFlow.first()
            val recent = modelRepository.syncBundledAssetModels()
            val faces = modelRepository.getEnrolledFaces()

            val availableProviders = engineManager.getAvailableProvidersSummary()

            _uiState.update {
                it.copy(
                    settings = savedSettings,
                    availableProviders = availableProviders,
                    recentModels = recent,
                    enrolledFaces = faces,
                    metrics = it.metrics.copy(providerActive = savedSettings.executionProvider.label),
                )
            }

            val preferredEntry = recent.firstOrNull { it.filePath == lastPath } ?: recent.firstOrNull()
            if (preferredEntry != null) {
                loadModelEntryInternal(preferredEntry, savedSettings)
            }
        }

        viewModelScope.launch {
            settingsRepository.settingsFlow.collect { latestSettings ->
                _uiState.update { current ->
                    val merged = latestSettings.copy(
                        confidenceThreshold = if (settingsPersistJob?.isActive == true) {
                            current.settings.confidenceThreshold
                        } else {
                            latestSettings.confidenceThreshold
                        },
                        iouThreshold = if (settingsPersistJob?.isActive == true) {
                            current.settings.iouThreshold
                        } else {
                            latestSettings.iouThreshold
                        },
                        numThreads = if (threadReloadJob?.isActive == true) {
                            current.settings.numThreads
                        } else {
                            latestSettings.numThreads
                        },
                    )
                    current.copy(settings = merged)
                }
            }
        }
    }

    fun setAnalyticsPreviewEnabled(enabled: Boolean) {
        analyticsPreviewEnabled = enabled
        rerunStaticInferenceIfNeeded()
    }

    fun clearStatusBanner() {
        _uiState.update { it.copy(statusBannerMessage = null) }
    }

    fun setTaskMode(mode: VisionTaskMode) {
        if (mode != VisionTaskMode.FACE_RECOGNITION) {
            synchronized(pipelineLock) {
                latestRawForFace?.let {
                    freeRawFrames.addLast(it)
                    latestRawForFace = null
                }
            }
        }
        _uiState.update { state ->
            state.copy(
                activeTaskMode = mode,
                cameraLineZoneOverlayEnabled = if (mode == VisionTaskMode.LINE_CROSSING) {
                    true
                } else {
                    state.cameraLineZoneOverlayEnabled
                },
                showFaceGallerySheet = if (mode == VisionTaskMode.FACE_RECOGNITION) {
                    state.showFaceGallerySheet
                } else {
                    false
                },
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun toggleFaceGallerySheet(visible: Boolean? = null) {
        _uiState.update {
            it.copy(showFaceGallerySheet = visible ?: !it.showFaceGallerySheet)
        }
    }

    fun toggleCameraLineZoneOverlay(visible: Boolean? = null) {
        _uiState.update { state ->
            val next = visible ?: !state.cameraLineZoneOverlayEnabled
            state.copy(
                cameraLineZoneOverlayEnabled = next,
                showCameraLineZoneSheet = if (!next) false else state.showCameraLineZoneSheet,
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun toggleCameraLineZoneSheet(visible: Boolean? = null) {
        _uiState.update { state ->
            val nextOpen = visible ?: !state.showCameraLineZoneSheet
            val ensureOverlay = if (nextOpen && !state.lineConfig.enabled && !state.zoneConfig.enabled) {
                true
            } else {
                state.cameraLineZoneOverlayEnabled || nextOpen
            }
            state.copy(
                showCameraLineZoneSheet = nextOpen,
                cameraLineZoneOverlayEnabled = ensureOverlay,
                showFaceGallerySheet = if (nextOpen) false else state.showFaceGallerySheet,
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun toggleAnalyticsLineZoneSheet(visible: Boolean? = null) {
        _uiState.update { state ->
            state.copy(showAnalyticsLineZoneSheet = visible ?: !state.showAnalyticsLineZoneSheet)
        }
    }

    fun selectCountingPreset(enableLine: Boolean, enableZone: Boolean) {
        _uiState.update { state ->
            state.copy(
                lineConfig = state.lineConfig.copy(enabled = enableLine),
                zoneConfig = state.zoneConfig.copy(enabled = enableZone),
                cameraLineZoneOverlayEnabled = enableLine || enableZone,
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun setLineEnabled(enabled: Boolean) {
        _uiState.update { state ->
            state.copy(
                lineConfig = state.lineConfig.copy(enabled = enabled),
                cameraLineZoneOverlayEnabled = if (enabled || state.zoneConfig.enabled) {
                    true
                } else {
                    false
                },
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun setZoneEnabled(enabled: Boolean) {
        _uiState.update { state ->
            state.copy(
                zoneConfig = state.zoneConfig.copy(enabled = enabled),
                cameraLineZoneOverlayEnabled = if (enabled || state.lineConfig.enabled) {
                    true
                } else {
                    false
                },
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    fun updateLineEndpoint(endpointIndex: Int, point: NormalizedPoint) {
        val clamped = NormalizedPoint(
            x = point.x.coerceIn(0.04f, 0.96f),
            y = point.y.coerceIn(0.12f, 0.88f),
        )
        _uiState.update { state ->
            val updatedLine = when (endpointIndex) {
                0 -> state.lineConfig.copy(start = clamped)
                1 -> state.lineConfig.copy(end = clamped)
                else -> state.lineConfig
            }
            state.copy(lineConfig = updatedLine)
        }
        scheduleDebouncedStaticRefresh()
    }

    fun updateLineDirectionMode(mode: LineDirectionMode) {
        _uiState.update { state ->
            state.copy(lineConfig = state.lineConfig.copy(directionMode = mode))
        }
        rerunStaticInferenceIfNeeded()
    }

    fun toggleLineFlipDirection() {
        _uiState.update { state ->
            state.copy(lineConfig = state.lineConfig.copy(flipDirection = !state.lineConfig.flipDirection))
        }
        rerunStaticInferenceIfNeeded()
    }

    fun updateZoneDirectionMode(mode: ZoneDirectionMode) {
        _uiState.update { state ->
            state.copy(zoneConfig = state.zoneConfig.copy(directionMode = mode))
        }
        rerunStaticInferenceIfNeeded()
    }

    private fun effectiveLineZoneConfigs(state: VisionUiState): Pair<LineCrossingConfig, ZonePolygonConfig> {
        val overlayActive = analyticsPreviewEnabled ||
            state.activeTaskMode == VisionTaskMode.LINE_CROSSING ||
            state.cameraLineZoneOverlayEnabled
        return if (overlayActive) {
            state.lineConfig to state.zoneConfig
        } else {
            state.lineConfig.copy(enabled = false) to state.zoneConfig.copy(enabled = false)
        }
    }

    fun switchToLiveCamera() {
        _uiState.update {
            it.copy(
                inputSourceMode = InputSourceMode.LIVE_CAMERA,
                detections = emptyList(),
            )
        }
        _overlayState.update {
            it.copy(
                detections = emptyList(),
                detectionCount = 0,
                topClassification = null,
            )
        }
    }

    fun selectStaticImage(uri: Uri) {
        viewModelScope.launch(inferenceDispatcher) {
            val bitmap = ImageDecoderUtil.decodeUriToUprightBitmap(getApplication(), uri)
            if (bitmap == null) {
                _uiState.update { it.copy(statusBannerMessage = "Could not decode selected image.") }
                return@launch
            }
            _uiState.update {
                it.copy(
                    inputSourceMode = InputSourceMode.STATIC_IMAGE,
                    staticBitmap = bitmap,
                    staticImageWidth = bitmap.width,
                    staticImageHeight = bitmap.height,
                    detections = emptyList(),
                )
            }
            _overlayState.update {
                it.copy(
                    detections = emptyList(),
                    liveFrameWidth = bitmap.width,
                    liveFrameHeight = bitmap.height,
                    detectionCount = 0,
                    topClassification = null,
                )
            }
            runStaticInferenceInternal(bitmap)
        }
    }

    fun importOnnxModel(uri: Uri) {
        viewModelScope.launch(inferenceDispatcher) {
            _uiState.update { it.copy(isModelLoading = true, statusBannerMessage = null) }
            val importResult = modelRepository.importOnnxFileFromUri(uri)
            importResult.onSuccess { entry ->
                loadModelEntryInternal(entry, _uiState.value.settings)
                _uiState.update {
                    it.copy(
                        recentModels = modelRepository.getRecentModels(),
                        isModelLoading = false,
                    )
                }
            }.onFailure { err ->
                _uiState.update {
                    it.copy(
                        isModelLoading = false,
                        statusBannerMessage = "Import failed: ${err.message}",
                    )
                }
            }
        }
    }

    fun importManifestOrLabels(uri: Uri, targetEntry: RecentModelEntry?) {
        viewModelScope.launch(inferenceDispatcher) {
            val activePath = _uiState.value.activeModel?.filePath
            val target = targetEntry ?: _uiState.value.recentModels.firstOrNull { it.filePath == activePath }
            val result = modelRepository.importManifestOrLabelsForModel(uri, target)
            result.onSuccess {
                val updatedList = modelRepository.getRecentModels()
                _uiState.update {
                    it.copy(
                        recentModels = updatedList,
                        statusBannerMessage = "Manifest / labels attached. Reloading session...",
                    )
                }
                val entryToReload = updatedList.firstOrNull { it.filePath == target?.filePath }
                if (entryToReload != null) {
                    loadModelEntryInternal(entryToReload, _uiState.value.settings)
                }
            }.onFailure { err ->
                _uiState.update { it.copy(statusBannerMessage = "Failed to import file: ${err.message}") }
            }
        }
    }

    fun hotSwapToModel(entry: RecentModelEntry) {
        viewModelScope.launch(inferenceDispatcher) {
            _uiState.update { it.copy(isModelLoading = true, statusBannerMessage = null) }
            loadModelEntryInternal(entry, _uiState.value.settings)
            _uiState.update {
                it.copy(
                    recentModels = modelRepository.getRecentModels(),
                    isModelLoading = false,
                )
            }
        }
    }

    private fun loadModelEntryInternal(entry: RecentModelEntry, settings: RuntimeSettings) {
        val modelFile = File(entry.filePath)
        val manifest = modelRepository.parseManifest(entry.manifestPath)
        val labelsTxt = modelRepository.parseLabelsTxt(entry.labelsPath)

        val result = engineManager.hotSwapModel(
            modelId = entry.id,
            modelFile = modelFile,
            manifest = manifest,
            labelsFromTxt = labelsTxt,
            settings = settings,
        )

        result.onSuccess { meta ->
            val updatedEntry = entry.copy(
                precisionLabel = meta.precisionLabel,
                taskName = meta.taskMode.name,
                summaryText = meta.summarySubtext,
                lastUsedEpochMs = System.currentTimeMillis(),
            )
            modelRepository.upsertRecentModel(updatedEntry)
            viewModelScope.launch {
                settingsRepository.saveLastModelPath(entry.filePath)
            }
            _uiState.update {
                it.copy(
                    activeModel = meta,
                    activeTaskMode = meta.taskMode,
                    recentModels = modelRepository.getRecentModels(),
                    metrics = it.metrics.copy(providerActive = meta.acceleratorLabel),
                    isModelLoading = false,
                    statusBannerMessage = "Loaded ${meta.fileName} (${meta.inputTensorShapeText}) • ${meta.acceleratorLabel}",
                )
            }
            val currentStatic = _uiState.value.staticBitmap
            if (_uiState.value.inputSourceMode == InputSourceMode.STATIC_IMAGE && currentStatic != null) {
                runStaticInferenceInternal(currentStatic)
            }
        }.onFailure { err ->
            _uiState.update {
                it.copy(
                    isModelLoading = false,
                    statusBannerMessage = "Model load failed: ${err.message}",
                )
            }
        }
    }

    /**
     * Non-blocking CameraX frame ingress:
     * Copies raw plane bytes in < 1ms into a pooled [RawCameraFrame] so CameraX can close
     * [ImageProxy] immediately, then wakes Stage 1 (Preprocess) -> Stage 2 (ORT Inference).
     */
    fun submitCameraFrame(imageProxy: ImageProxy, mirrorHorizontally: Boolean) {
        if (_uiState.value.inputSourceMode != InputSourceMode.LIVE_CAMERA) return

        val targetFrame = synchronized(pipelineLock) {
            freeRawFrames.removeFirstOrNull()
                ?: pendingRawFrame?.also { pendingRawFrame = null }
        } ?: return

        val copied = CameraFrameProcessor.copyImageProxyToRawFrame(
            imageProxy = imageProxy,
            mirrorHorizontally = mirrorHorizontally,
            target = targetFrame,
            sequence = frameSequence.incrementAndGet(),
        )
        if (!copied) {
            synchronized(pipelineLock) { freeRawFrames.addLast(targetFrame) }
            return
        }

        if (!engineManager.hasLoadedModel()) {
            val uw = targetFrame.uprightWidth.coerceAtLeast(1)
            val uh = targetFrame.uprightHeight.coerceAtLeast(1)
            synchronized(pipelineLock) {
                if (_uiState.value.activeTaskMode == VisionTaskMode.FACE_RECOGNITION) {
                    latestRawForFace?.let { freeRawFrames.addLast(it) }
                    latestRawForFace = targetFrame
                } else {
                    latestRawForFace?.let {
                        freeRawFrames.addLast(it)
                        latestRawForFace = null
                    }
                    freeRawFrames.addLast(targetFrame)
                }
            }
            val cur = _overlayState.value
            if (cur.liveFrameWidth != uw || cur.liveFrameHeight != uh) {
                _overlayState.value = cur.copy(liveFrameWidth = uw, liveFrameHeight = uh)
            }
            return
        }

        synchronized(pipelineLock) {
            val stalePending = pendingRawFrame
            pendingRawFrame = targetFrame
            if (stalePending != null) {
                freeRawFrames.addLast(stalePending)
            }
            if (!preprocessScheduled) {
                preprocessScheduled = true
                preprocessExecutor.execute(preprocessTask)
            }
        }
    }

    private fun scheduleDebouncedStaticRefresh() {
        val state = _uiState.value
        if (state.inputSourceMode != InputSourceMode.STATIC_IMAGE || state.staticBitmap == null) return
        debouncedStaticJob?.cancel()
        debouncedStaticJob = viewModelScope.launch {
            delay(120L)
            rerunStaticInferenceIfNeeded()
        }
    }

    private fun rerunStaticInferenceIfNeeded() {
        val state = _uiState.value
        val bitmap = state.staticBitmap ?: return
        if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
            viewModelScope.launch(inferenceDispatcher) {
                runStaticInferenceInternal(bitmap)
            }
        }
    }

    private fun runStaticInferenceInternal(bitmap: Bitmap) {
        val state = _uiState.value
        if (!engineManager.hasLoadedModel()) {
            _uiState.update {
                it.copy(
                    statusBannerMessage = "Static image loaded. Load a .tflite or .onnx model in Models tab to run inference.",
                )
            }
            return
        }

        val (effLineConfig, effZoneConfig) = effectiveLineZoneConfigs(state)
        val result = engineManager.runInference(
            bitmap = bitmap,
            activeTask = state.activeTaskMode,
            settings = state.settings,
            lineConfig = effLineConfig,
            zoneConfig = effZoneConfig,
            enrolledFaces = state.enrolledFaces,
            isLiveStream = false,
        )

        val staticFps = if (result.latencyMs > 0f) (1000f / result.latencyMs).toInt().coerceAtLeast(1) else 0
        _overlayState.value = VisionOverlayState(
            detections = result.detections,
            analytics = result.analytics,
            liveFrameWidth = bitmap.width,
            liveFrameHeight = bitmap.height,
            fps = staticFps,
            latencyMs = result.latencyMs,
            preprocessMs = result.preprocessMs,
            inferMs = result.inferMs,
            decodeMs = result.decodeMs,
            detectionCount = result.detections.size,
            topClassification = result.topClassification,
        )

        _uiState.update { current ->
            current.copy(
                detections = result.detections,
                analytics = result.analytics,
                metrics = InferenceMetrics(
                    fps = staticFps,
                    latencyMs = result.latencyMs,
                    preprocessMs = result.preprocessMs,
                    inferMs = result.inferMs,
                    decodeMs = result.decodeMs,
                    detectionCount = result.detections.size,
                    topClassification = result.topClassification,
                    providerActive = current.activeModel?.acceleratorLabel ?: current.settings.executionProvider.label,
                ),
                statusBannerMessage = result.errorMessage,
            )
        }
    }

    fun updateConfidenceThreshold(value: Float) {
        val clamped = value.coerceIn(0.10f, 0.95f)
        if (abs(clamped - _uiState.value.settings.confidenceThreshold) < 1e-4f) return
        _uiState.update { it.copy(settings = it.settings.copy(confidenceThreshold = clamped)) }
        scheduleThresholdPersistAndStaticRefresh()
    }

    fun updateIouThreshold(value: Float) {
        val clamped = value.coerceIn(0.15f, 0.85f)
        if (abs(clamped - _uiState.value.settings.iouThreshold) < 1e-4f) return
        _uiState.update { it.copy(settings = it.settings.copy(iouThreshold = clamped)) }
        scheduleThresholdPersistAndStaticRefresh()
    }

    private fun scheduleThresholdPersistAndStaticRefresh() {
        settingsPersistJob?.cancel()
        settingsPersistJob = viewModelScope.launch {
            delay(180L)
            val latest = _uiState.value.settings
            settingsRepository.updateSettings {
                it.copy(
                    confidenceThreshold = latest.confidenceThreshold,
                    iouThreshold = latest.iouThreshold,
                )
            }
            rerunStaticInferenceIfNeeded()
        }
    }

    fun updateExecutionProvider(provider: ExecutionProviderOption) {
        if (_uiState.value.settings.executionProvider == provider) return
        threadReloadJob?.cancel()
        viewModelScope.launch(inferenceDispatcher) {
            val updatedSettings = _uiState.value.settings.copy(executionProvider = provider)
            _uiState.update { it.copy(settings = updatedSettings) }
            settingsRepository.updateSettings {
                it.copy(
                    executionProvider = provider,
                    numThreads = updatedSettings.numThreads,
                )
            }
            val activePath = _uiState.value.activeModel?.filePath
            val activeEntry = _uiState.value.recentModels.firstOrNull { it.filePath == activePath }
            if (activeEntry != null) {
                loadModelEntryInternal(activeEntry, updatedSettings)
            }
        }
    }

    fun updateNumThreads(threads: Int) {
        val clamped = threads.coerceIn(1, 8)
        if (clamped == _uiState.value.settings.numThreads) return
        _uiState.update { it.copy(settings = it.settings.copy(numThreads = clamped)) }
        threadReloadJob?.cancel()
        threadReloadJob = viewModelScope.launch(inferenceDispatcher) {
            delay(250L)
            val updatedSettings = _uiState.value.settings.copy(numThreads = clamped)
            settingsRepository.updateSettings { it.copy(numThreads = clamped) }
            val activePath = _uiState.value.activeModel?.filePath
            val activeEntry = _uiState.value.recentModels.firstOrNull { it.filePath == activePath }
            if (activeEntry != null) {
                loadModelEntryInternal(activeEntry, updatedSettings)
            }
        }
    }

    fun toggleFrontCamera() {
        viewModelScope.launch {
            settingsRepository.updateSettings { it.copy(useFrontCamera = !it.useFrontCamera) }
        }
    }

    fun toggleTrajectories() {
        viewModelScope.launch {
            settingsRepository.updateSettings { it.copy(showTrajectories = !it.showTrajectories) }
        }
    }

    fun setTargetResolution(width: Int, height: Int) {
        viewModelScope.launch {
            settingsRepository.updateSettings {
                it.copy(targetResolutionWidth = width, targetResolutionHeight = height)
            }
        }
    }

    fun updateColabNotebookUrl(rawUrl: String) {
        val cleaned = rawUrl.trim()
        viewModelScope.launch {
            settingsRepository.updateSettings { it.copy(colabNotebookUrl = cleaned) }
        }
        _uiState.update { it.copy(settings = it.settings.copy(colabNotebookUrl = cleaned)) }
    }

    fun notifyStatusMessage(message: String) {
        _uiState.update { it.copy(statusBannerMessage = message) }
    }

    fun enrollFaceFromCurrentViewport(name: String) {
        viewModelScope.launch(inferenceDispatcher) {
            val state = _uiState.value
            val overlay = _overlayState.value
            val sourceBitmap = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                state.staticBitmap
            } else {
                val poppedRaw = synchronized(pipelineLock) {
                    latestRawForFace.also { latestRawForFace = null }
                }
                if (poppedRaw != null) {
                    try {
                        CameraFrameProcessor.rawFrameToUprightBitmap(poppedRaw)
                    } finally {
                        synchronized(pipelineLock) { freeRawFrames.addLast(poppedRaw) }
                    }
                } else {
                    null
                }
            }
            if (sourceBitmap == null) {
                _uiState.update {
                    it.copy(statusBannerMessage = "No camera frame or image available to enroll.")
                }
                return@launch
            }
            val activeDetections = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                state.detections
            } else {
                overlay.detections
            }
            val primaryDetection = activeDetections.firstOrNull {
                it.label.contains("face", true) || it.label.contains("person", true)
            } ?: activeDetections.firstOrNull()

            val targetBox = primaryDetection?.box ?: NormalizedBox(0.28f, 0.22f, 0.72f, 0.68f)
            modelRepository.enrollFace(
                name = name,
                sourceBitmap = sourceBitmap,
                faceBox = targetBox,
                embeddingOverride = primaryDetection?.embedding,
            )
            _uiState.update {
                it.copy(
                    enrolledFaces = modelRepository.getEnrolledFaces(),
                    statusBannerMessage = "Enrolled \"$name\" into local face gallery.",
                )
            }
            rerunStaticInferenceIfNeeded()
        }
    }

    fun enrollFaceFromPhotoUri(name: String, uri: Uri) {
        viewModelScope.launch(inferenceDispatcher) {
            val bitmap = ImageDecoderUtil.decodeUriToUprightBitmap(getApplication(), uri, maxDimension = 800)
            if (bitmap == null) {
                _uiState.update { it.copy(statusBannerMessage = "Failed to decode enrollment photo.") }
                return@launch
            }
            val centerBox = NormalizedBox(0.20f, 0.15f, 0.80f, 0.85f)
            modelRepository.enrollFace(name = name, sourceBitmap = bitmap, faceBox = centerBox)
            _uiState.update {
                it.copy(
                    enrolledFaces = modelRepository.getEnrolledFaces(),
                    statusBannerMessage = "Enrolled \"$name\" from photo.",
                )
            }
            rerunStaticInferenceIfNeeded()
        }
    }

    fun removeEnrolledFace(faceId: String) {
        viewModelScope.launch(inferenceDispatcher) {
            modelRepository.removeEnrolledFace(faceId)
            _uiState.update {
                it.copy(enrolledFaces = modelRepository.getEnrolledFaces())
            }
            rerunStaticInferenceIfNeeded()
        }
    }

    fun clearAllEnrolledFaces() {
        viewModelScope.launch(inferenceDispatcher) {
            modelRepository.clearEnrolledFaces()
            _uiState.update {
                it.copy(
                    enrolledFaces = emptyList(),
                    statusBannerMessage = "Cleared local face gallery.",
                )
            }
        }
    }

    fun updateZoneVertex(index: Int, point: NormalizedPoint) {
        _uiState.update { state ->
            val currentVerts = state.zoneConfig.vertices.toMutableList()
            if (index in currentVerts.indices) {
                currentVerts[index] = NormalizedPoint(
                    x = point.x.coerceIn(0.05f, 0.95f),
                    y = point.y.coerceIn(0.15f, 0.88f),
                )
            }
            state.copy(zoneConfig = state.zoneConfig.copy(vertices = currentVerts))
        }
        scheduleDebouncedStaticRefresh()
    }

    fun resetAnalyticsAndGeometry() {
        engineManager.resetAnalytics()
        _overlayState.update {
            it.copy(analytics = AnalyticsSnapshot())
        }
        _uiState.update { state ->
            state.copy(
                lineConfig = LineCrossingConfig(
                    enabled = state.lineConfig.enabled,
                    directionMode = state.lineConfig.directionMode,
                    flipDirection = state.lineConfig.flipDirection,
                ),
                zoneConfig = ZonePolygonConfig(
                    enabled = state.zoneConfig.enabled,
                    directionMode = state.zoneConfig.directionMode,
                ),
                analytics = AnalyticsSnapshot(),
                statusBannerMessage = "Counters, line endpoints, and zone geometry reset.",
            )
        }
        rerunStaticInferenceIfNeeded()
    }

    override fun onCleared() {
        super.onCleared()
        debouncedStaticJob?.cancel()
        settingsPersistJob?.cancel()
        threadReloadJob?.cancel()
        preprocessExecutor.shutdownNow()
        inferenceExecutor.execute {
            engineManager.release()
        }
        inferenceExecutor.shutdown()
    }
}
