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
        }
    }

    suspend fun saveLastModelPath(path: String) {
        context.visionSettingsDataStore.edit { prefs ->
            prefs[Keys.LAST_MODEL_PATH] = path
        }
    }

    companion object {
        fun parseExecutionProvider(raw: String?): ExecutionProviderOption = when (raw) {
            null -> ExecutionProviderOption.AUTO
            "CPU_XNNPACK" -> ExecutionProviderOption.XNNPACK
            "NNAPI", "NNAPI_FP16" -> ExecutionProviderOption.NPU
            else -> runCatching { ExecutionProviderOption.valueOf(raw) }
                .getOrDefault(ExecutionProviderOption.AUTO)
        }
    }
}
