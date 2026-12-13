package com.example.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.camera.ImageDecoderUtil
import com.example.data.ModelRepository
import com.example.data.SettingsRepository
import com.example.engine.OnnxEngineManager
import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.ExecutionProviderOption
import com.example.model.FaceEnrollment
import com.example.model.InferenceMetrics
import com.example.model.InputSourceMode
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.OnnxModelMetadata
import com.example.model.RecentModelEntry
import com.example.model.RuntimeSettings
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import java.io.File
import java.util.concurrent.Executors
import kotlinx.coroutines.asCoroutineDispatcher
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
    val enrolledFaces: List<FaceEnrollment> = emptyList(),
    val settings: RuntimeSettings = RuntimeSettings(),
    val availableProviders: List<String> = emptyList(),
    val isModelLoading: Boolean = false,
    val statusBannerMessage: String? = null,
    val showFaceGallerySheet: Boolean = false,
)

class VisionViewModel(application: Application) : AndroidViewModel(application) {

    private val modelRepository = ModelRepository(application)
    private val settingsRepository = SettingsRepository(application)
    private val engineManager = OnnxEngineManager()

    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val inferenceDispatcher = inferenceExecutor.asCoroutineDispatcher()

    private val _uiState = MutableStateFlow(VisionUiState())
    val uiState: StateFlow<VisionUiState> = _uiState.asStateFlow()

    @Volatile
    private var latestCameraFrame: Bitmap? = null
    private var lastThumbnailUpdateMs: Long = 0L

    val modelsDirectoryPath: String
        get() = modelRepository.modelsDir.absolutePath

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
                _uiState.update { it.copy(settings = latestSettings) }
            }
        }
    }

    fun clearStatusBanner() {
        _uiState.update { it.copy(statusBannerMessage = null) }
    }

    fun setTaskMode(mode: VisionTaskMode) {
        _uiState.update { state ->
            state.copy(
                activeTaskMode = mode,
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

    fun switchToLiveCamera() {
        _uiState.update {
            it.copy(
                inputSourceMode = InputSourceMode.LIVE_CAMERA,
                detections = emptyList(),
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

    fun onCameraFrame(bitmap: Bitmap) {
        val state = _uiState.value
        if (state.inputSourceMode != InputSourceMode.LIVE_CAMERA) return

        latestCameraFrame = bitmap
        val now = System.currentTimeMillis()
        if (now - lastThumbnailUpdateMs > 450L) {
            lastThumbnailUpdateMs = now
            val thumbCopy = Bitmap.createScaledBitmap(bitmap, 220, 140, true)
            _uiState.update { it.copy(liveThumbnailBitmap = thumbCopy) }
        }

        if (!engineManager.hasLoadedModel()) {
            _uiState.update {
                it.copy(
                    liveFrameWidth = bitmap.width,
                    liveFrameHeight = bitmap.height,
                )
            }
            return
        }

        val frameResult = engineManager.runInference(
            bitmap = bitmap,
            activeTask = state.activeTaskMode,
            settings = state.settings,
            lineConfig = state.lineConfig,
            zoneConfig = state.zoneConfig,
            enrolledFaces = state.enrolledFaces,
            isLiveStream = true,
        )

        _uiState.update { current ->
            current.copy(
                liveFrameWidth = bitmap.width,
                liveFrameHeight = bitmap.height,
                detections = frameResult.detections,
                analytics = frameResult.analytics,
                metrics = InferenceMetrics(
                    fps = frameResult.fps,
                    latencyMs = frameResult.latencyMs,
                    detectionCount = frameResult.detections.size,
                    topClassification = frameResult.topClassification,
                    providerActive = current.activeModel?.acceleratorLabel ?: current.settings.executionProvider.label,
                ),
            )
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
                    statusBannerMessage = "Static image loaded. Load an .onnx model in Models tab to run inference.",
                )
            }
            return
        }

        val result = engineManager.runInference(
            bitmap = bitmap,
            activeTask = state.activeTaskMode,
            settings = state.settings,
            lineConfig = state.lineConfig,
            zoneConfig = state.zoneConfig,
            enrolledFaces = state.enrolledFaces,
            isLiveStream = false,
        )

        _uiState.update { current ->
            current.copy(
                detections = result.detections,
                analytics = result.analytics,
                metrics = InferenceMetrics(
                    fps = if (result.latencyMs > 0f) (1000f / result.latencyMs).toInt().coerceAtLeast(1) else 0,
                    latencyMs = result.latencyMs,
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
        viewModelScope.launch {
            settingsRepository.updateSettings { it.copy(confidenceThreshold = clamped) }
        }
        _uiState.update { it.copy(settings = it.settings.copy(confidenceThreshold = clamped)) }
        rerunStaticInferenceIfNeeded()
    }

    fun updateIouThreshold(value: Float) {
        val clamped = value.coerceIn(0.15f, 0.85f)
        viewModelScope.launch {
            settingsRepository.updateSettings { it.copy(iouThreshold = clamped) }
        }
        _uiState.update { it.copy(settings = it.settings.copy(iouThreshold = clamped)) }
        rerunStaticInferenceIfNeeded()
    }

    fun updateExecutionProvider(provider: ExecutionProviderOption) {
        viewModelScope.launch(inferenceDispatcher) {
            settingsRepository.updateSettings { it.copy(executionProvider = provider) }
            val updatedSettings = _uiState.value.settings.copy(executionProvider = provider)
            _uiState.update { it.copy(settings = updatedSettings) }
            val activePath = _uiState.value.activeModel?.filePath
            val activeEntry = _uiState.value.recentModels.firstOrNull { it.filePath == activePath }
            if (activeEntry != null) {
                loadModelEntryInternal(activeEntry, updatedSettings)
            }
        }
    }

    fun updateNumThreads(threads: Int) {
        val clamped = threads.coerceIn(1, 8)
        viewModelScope.launch(inferenceDispatcher) {
            settingsRepository.updateSettings { it.copy(numThreads = clamped) }
            val updatedSettings = _uiState.value.settings.copy(numThreads = clamped)
            _uiState.update { it.copy(settings = updatedSettings) }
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

    fun enrollFaceFromCurrentViewport(name: String) {
        viewModelScope.launch(inferenceDispatcher) {
            val state = _uiState.value
            val sourceBitmap = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                state.staticBitmap
            } else {
                latestCameraFrame
            }
            if (sourceBitmap == null) {
                _uiState.update {
                    it.copy(statusBannerMessage = "No camera frame or image available to enroll.")
                }
                return@launch
            }
            val primaryDetection = state.detections.firstOrNull {
                it.label.contains("face", true) || it.label.contains("person", true)
            } ?: state.detections.firstOrNull()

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
    }

    fun resetAnalyticsAndGeometry() {
        engineManager.resetAnalytics()
        _uiState.update {
            it.copy(
                lineConfig = LineCrossingConfig(),
                zoneConfig = ZonePolygonConfig(),
                analytics = AnalyticsSnapshot(),
                statusBannerMessage = "Counters and Zone A geometry reset.",
            )
        }
    }

    override fun onCleared() {
        super.onCleared()
        engineManager.release()
        inferenceExecutor.shutdownNow()
    }
}
