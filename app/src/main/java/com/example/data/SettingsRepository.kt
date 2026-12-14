package com.example.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.model.ExecutionProviderOption
import com.example.model.RuntimeSettings
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.visionSettingsDataStore by preferencesDataStore(name = "mobile_vision_settings")

class SettingsRepository(private val context: Context) {

    private object Keys {
        val EXECUTION_PROVIDER = stringPreferencesKey("execution_provider")
        val NUM_THREADS = intPreferencesKey("num_threads")
        val CONFIDENCE_THRESHOLD = floatPreferencesKey("confidence_threshold")
        val IOU_THRESHOLD = floatPreferencesKey("iou_threshold")
        val RES_WIDTH = intPreferencesKey("res_width")
        val RES_HEIGHT = intPreferencesKey("res_height")
        val USE_FRONT_CAMERA = booleanPreferencesKey("use_front_camera")
        val SHOW_TRAJECTORIES = booleanPreferencesKey("show_trajectories")
        val LAST_MODEL_PATH = stringPreferencesKey("last_model_path")
        val COLAB_NOTEBOOK_URL = stringPreferencesKey("colab_notebook_url")
    }

    val settingsFlow: Flow<RuntimeSettings> = context.visionSettingsDataStore.data.map { prefs ->
        RuntimeSettings(
            executionProvider = parseExecutionProvider(prefs[Keys.EXECUTION_PROVIDER]),
            numThreads = prefs[Keys.NUM_THREADS] ?: 4,
            confidenceThreshold = prefs[Keys.CONFIDENCE_THRESHOLD] ?: 0.55f,
            iouThreshold = prefs[Keys.IOU_THRESHOLD] ?: 0.45f,
            targetResolutionWidth = prefs[Keys.RES_WIDTH] ?: 640,
            targetResolutionHeight = prefs[Keys.RES_HEIGHT] ?: 480,
            useFrontCamera = prefs[Keys.USE_FRONT_CAMERA] ?: false,
            showTrajectories = prefs[Keys.SHOW_TRAJECTORIES] ?: true,
            colabNotebookUrl = prefs[Keys.COLAB_NOTEBOOK_URL] ?: DEFAULT_COLAB_REPO,
        )
    }

    val lastModelPathFlow: Flow<String?> = context.visionSettingsDataStore.data.map { prefs ->
        prefs[Keys.LAST_MODEL_PATH]
    }

    suspend fun updateSettings(transform: (RuntimeSettings) -> RuntimeSettings) {
        context.visionSettingsDataStore.edit { prefs ->
            val current = RuntimeSettings(
                executionProvider = parseExecutionProvider(prefs[Keys.EXECUTION_PROVIDER]),
                numThreads = prefs[Keys.NUM_THREADS] ?: 4,
                confidenceThreshold = prefs[Keys.CONFIDENCE_THRESHOLD] ?: 0.55f,
                iouThreshold = prefs[Keys.IOU_THRESHOLD] ?: 0.45f,
                targetResolutionWidth = prefs[Keys.RES_WIDTH] ?: 640,
                targetResolutionHeight = prefs[Keys.RES_HEIGHT] ?: 480,
                useFrontCamera = prefs[Keys.USE_FRONT_CAMERA] ?: false,
                showTrajectories = prefs[Keys.SHOW_TRAJECTORIES] ?: true,
                colabNotebookUrl = prefs[Keys.COLAB_NOTEBOOK_URL] ?: DEFAULT_COLAB_REPO,
            )
            val updated = transform(current)
            prefs[Keys.EXECUTION_PROVIDER] = updated.executionProvider.name
            prefs[Keys.NUM_THREADS] = updated.numThreads
            prefs[Keys.CONFIDENCE_THRESHOLD] = updated.confidenceThreshold
            prefs[Keys.IOU_THRESHOLD] = updated.iouThreshold
            prefs[Keys.RES_WIDTH] = updated.targetResolutionWidth
            prefs[Keys.RES_HEIGHT] = updated.targetResolutionHeight
            prefs[Keys.USE_FRONT_CAMERA] = updated.useFrontCamera
            prefs[Keys.SHOW_TRAJECTORIES] = updated.showTrajectories
            prefs[Keys.COLAB_NOTEBOOK_URL] = updated.colabNotebookUrl
        }
    }

    suspend fun saveLastModelPath(path: String) {
        context.visionSettingsDataStore.edit { prefs ->
            prefs[Keys.LAST_MODEL_PATH] = path
        }
    }

    companion object {
        const val DEFAULT_COLAB_REPO = "Muhammad-Yunus/MobileVision"
        const val NOTEBOOK_REPO_PATH = "tools/Mobile_Vision_Model_Converter.ipynb"
        const val DEFAULT_COLAB_URL =
            "https://colab.research.google.com/github/$DEFAULT_COLAB_REPO/blob/main/$NOTEBOOK_REPO_PATH"
        private val OWNER_REPO_REGEX = Regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

        fun parseExecutionProvider(raw: String?): ExecutionProviderOption = when (raw) {
            null -> ExecutionProviderOption.AUTO
            "CPU_XNNPACK" -> ExecutionProviderOption.XNNPACK
            "NNAPI", "NNAPI_FP16" -> ExecutionProviderOption.NPU
            else -> runCatching { ExecutionProviderOption.valueOf(raw) }
                .getOrDefault(ExecutionProviderOption.AUTO)
        }

        fun resolveColabNotebookUrl(rawInput: String?): String {
            val trimmed = rawInput?.trim().orEmpty()
            if (trimmed.isEmpty() || '<' in trimmed || '>' in trimmed) {
                return DEFAULT_COLAB_URL
            }
            if (OWNER_REPO_REGEX.matches(trimmed)) {
                return "https://colab.research.google.com/github/$trimmed/blob/main/$NOTEBOOK_REPO_PATH"
            }
            if (trimmed.startsWith("https://github.com/") || trimmed.startsWith("http://github.com/")) {
                val clean = trimmed
                    .removePrefix("https://github.com/")
                    .removePrefix("http://github.com/")
                    .trim('/')
                val parts = clean.split('/')
                if (parts.size == 2) {
                    return "https://colab.research.google.com/github/${parts[0]}/${parts[1]}/blob/main/$NOTEBOOK_REPO_PATH"
                }
                if (parts.size >= 4 && parts[2] == "blob") {
                    return "https://colab.research.google.com/github/$clean"
                }
            }
            return if (trimmed.startsWith("https://") || trimmed.startsWith("http://")) {
                trimmed
            } else {
                DEFAULT_COLAB_URL
            }
        }
    }
}
