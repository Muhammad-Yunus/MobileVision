package com.example.data

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.provider.OpenableColumns
import com.example.engine.TensorPreprocessor
import com.example.model.FaceEnrollment
import com.example.model.ModelManifest
import com.example.model.NormalizedBox
import com.example.model.RecentModelEntry
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

class ModelRepository(private val context: Context) {

    private val json = Json {
        ignoreUnknownKeys = true
        prettyPrint = true
        encodeDefaults = true
    }

    val modelsDir: File by lazy {
        File(context.filesDir, "models").apply { mkdirs() }
    }

    private val facesDir: File by lazy {
        File(context.filesDir, "faces").apply { mkdirs() }
    }

    private val recentModelsFile: File by lazy {
        File(modelsDir, "recent_models.json")
    }

    private val faceGalleryFile: File by lazy {
        File(facesDir, "gallery.json")
    }

    private fun isSupportedModelName(fileName: String): Boolean {
        val lower = fileName.lowercase()
        return lower.endsWith(".onnx") || lower.endsWith(".tflite") || lower.endsWith(".lite")
    }

    fun syncBundledAssetModels(): List<RecentModelEntry> {
        val assetModels = runCatching { context.assets.list("models")?.toList().orEmpty() }
            .getOrDefault(emptyList())

        for (fileName in assetModels) {
            if (isSupportedModelName(fileName) ||
                fileName.endsWith(".json", ignoreCase = true) ||
                fileName.endsWith(".txt", ignoreCase = true)
            ) {
                val target = File(modelsDir, fileName)
                if (!target.exists()) {
                    context.assets.open("models/$fileName").use { input ->
                        FileOutputStream(target).use { output ->
                            input.copyTo(output)
                        }
                    }
                }
            }
        }
        return getRecentModels()
    }

    fun getRecentModels(): List<RecentModelEntry> {
        val persisted = if (recentModelsFile.exists()) {
            runCatching {
                json.decodeFromString<List<RecentModelEntry>>(recentModelsFile.readText())
            }.getOrDefault(emptyList())
        } else {
            emptyList()
        }.filter { File(it.filePath).exists() }.toMutableList()

        // Also discover any .onnx / .tflite models placed directly into filesDir/models/
        val discoveredFiles = modelsDir.listFiles { f -> f.isFile && isSupportedModelName(f.name) }
            .orEmpty()
        for (modelFile in discoveredFiles) {
            if (persisted.none { it.filePath == modelFile.absolutePath }) {
                val base = modelFile.nameWithoutExtension
                val companionJson = File(modelsDir, "$base.json").takeIf { it.exists() }
                    ?: File(modelsDir, "${base}_manifest.json").takeIf { it.exists() }
                val companionTxt = File(modelsDir, "$base.txt").takeIf { it.exists() }
                    ?: File(modelsDir, "labels.txt").takeIf { it.exists() }
                val runtimeTag = if (modelFile.extension.equals("onnx", ignoreCase = true)) {
                    "Local ONNX"
                } else {
                    "Local LiteRT"
                }

                persisted.add(
                    RecentModelEntry(
                        id = modelFile.name,
                        fileName = modelFile.name,
                        filePath = modelFile.absolutePath,
                        manifestPath = companionJson?.absolutePath,
                        labelsPath = companionTxt?.absolutePath,
                        summaryText = "${modelFile.length() / 1024} KB • $runtimeTag",
                        lastUsedEpochMs = modelFile.lastModified(),
                    )
                )
            }
        }

        val sorted = persisted.sortedByDescending { it.lastUsedEpochMs }
        saveRecentModels(sorted)
        return sorted
    }

    fun importOnnxFileFromUri(uri: Uri): Result<RecentModelEntry> = runCatching {
        val originalName = queryDisplayName(uri) ?: "model_${System.currentTimeMillis()}.tflite"
        if (originalName.contains('.') && !isSupportedModelName(originalName)) {
            throw IllegalArgumentException(
                "Unsupported file '$originalName'. Select a .tflite or .onnx model file."
            )
        }
        val safeName = if (isSupportedModelName(originalName)) {
            originalName
        } else {
            "$originalName.onnx"
        }
        val destFile = File(modelsDir, safeName)
        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(destFile).use { output ->
                input.copyTo(output)
            }
        } ?: throw IllegalStateException("Unable to read selected model file.")

        if (destFile.length() == 0L) {
            destFile.delete()
            throw IllegalStateException("Selected model file is empty.")
        }

        val base = destFile.nameWithoutExtension
        val manifestFile = File(modelsDir, "$base.json").takeIf { it.exists() }
            ?: File(modelsDir, "${base}_manifest.json").takeIf { it.exists() }
        val labelsFile = File(modelsDir, "$base.txt").takeIf { it.exists() }
            ?: File(modelsDir, "labels.txt").takeIf { it.exists() }
        val runtimeTag = if (destFile.extension.equals("onnx", ignoreCase = true)) {
            "Imported ONNX"
        } else {
            "Imported LiteRT"
        }

        val entry = RecentModelEntry(
            id = safeName,
            fileName = safeName,
            filePath = destFile.absolutePath,
            manifestPath = manifestFile?.absolutePath,
            labelsPath = labelsFile?.absolutePath,
            summaryText = "${destFile.length() / 1024} KB • $runtimeTag",
            lastUsedEpochMs = System.currentTimeMillis(),
        )
        upsertRecentModel(entry)
        entry
    }

    fun importManifestOrLabelsForModel(uri: Uri, targetModel: RecentModelEntry?): Result<String> = runCatching {
        val name = queryDisplayName(uri) ?: "manifest.json"
        val isJson = name.endsWith(".json", ignoreCase = true)
        val destName = if (targetModel != null) {
            val base = File(targetModel.filePath).nameWithoutExtension
            if (isJson) "$base.json" else "$base.txt"
        } else {
            name
        }
        val destFile = File(modelsDir, destName)
        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(destFile).use { output ->
                input.copyTo(output)
            }
        } ?: throw IllegalStateException("Unable to read selected file.")

        if (targetModel != null) {
            val updated = if (isJson) {
                targetModel.copy(manifestPath = destFile.absolutePath)
            } else {
                targetModel.copy(labelsPath = destFile.absolutePath)
            }
            upsertRecentModel(updated)
        }
        destFile.absolutePath
    }

    fun parseManifest(manifestPath: String?): ModelManifest? {
        if (manifestPath.isNullOrBlank()) return null
        val file = File(manifestPath)
        if (!file.exists()) return null
        return runCatching {
            json.decodeFromString<ModelManifest>(file.readText())
        }.getOrNull()
    }

    fun parseLabelsTxt(labelsPath: String?): List<String> {
        if (labelsPath.isNullOrBlank()) return emptyList()
        val file = File(labelsPath)
        if (!file.exists()) return emptyList()
        return runCatching {
            file.readLines().map { it.trim() }.filter { it.isNotEmpty() }
        }.getOrDefault(emptyList())
    }

    fun upsertRecentModel(entry: RecentModelEntry) {
        val current = if (recentModelsFile.exists()) {
            runCatching {
                json.decodeFromString<List<RecentModelEntry>>(recentModelsFile.readText())
            }.getOrDefault(emptyList()).toMutableList()
        } else {
            mutableListOf()
        }
        current.removeAll { it.filePath == entry.filePath }
        current.add(0, entry)
        saveRecentModels(current.take(15))
    }

    private fun saveRecentModels(entries: List<RecentModelEntry>) {
        runCatching {
            recentModelsFile.writeText(json.encodeToString(entries))
        }
    }

    fun getEnrolledFaces(): List<FaceEnrollment> {
        if (!faceGalleryFile.exists()) return emptyList()
        return runCatching {
            json.decodeFromString<List<FaceEnrollment>>(faceGalleryFile.readText())
        }.getOrDefault(emptyList())
    }

    fun enrollFace(
        name: String,
        sourceBitmap: Bitmap,
        faceBox: NormalizedBox,
        embeddingOverride: FloatArray? = null,
    ): FaceEnrollment {
        val id = UUID.randomUUID().toString()
        val x1 = (faceBox.left * sourceBitmap.width).toInt().coerceIn(0, sourceBitmap.width - 1)
        val y1 = (faceBox.top * sourceBitmap.height).toInt().coerceIn(0, sourceBitmap.height - 1)
        val w = ((faceBox.right - faceBox.left) * sourceBitmap.width).toInt().coerceIn(1, sourceBitmap.width - x1)
        val h = ((faceBox.bottom - faceBox.top) * sourceBitmap.height).toInt().coerceIn(1, sourceBitmap.height - y1)

        val crop = Bitmap.createBitmap(sourceBitmap, x1, y1, w, h)
        val thumb = Bitmap.createScaledBitmap(crop, 128, 128, true)
        if (crop !== sourceBitmap) crop.recycle()

        val thumbFile = File(facesDir, "face_$id.jpg")
        FileOutputStream(thumbFile).use { out ->
            thumb.compress(Bitmap.CompressFormat.JPEG, 90, out)
        }
        thumb.recycle()

        val embedding = (embeddingOverride ?: TensorPreprocessor.extractAppearanceSignature(sourceBitmap, faceBox)).toList()
        val enrollment = FaceEnrollment(
            id = id,
            name = name.trim().ifEmpty { "Subject ${getEnrolledFaces().size + 1}" },
            thumbnailPath = thumbFile.absolutePath,
            embedding = embedding,
            createdAtMs = System.currentTimeMillis(),
        )
        val updated = getEnrolledFaces() + enrollment
        faceGalleryFile.writeText(json.encodeToString(updated))
        return enrollment
    }

    fun removeEnrolledFace(faceId: String) {
        val current = getEnrolledFaces()
        val target = current.firstOrNull { it.id == faceId }
        target?.thumbnailPath?.let { File(it).delete() }
        val updated = current.filterNot { it.id == faceId }
        faceGalleryFile.writeText(json.encodeToString(updated))
    }

    fun clearEnrolledFaces() {
        getEnrolledFaces().forEach { File(it.thumbnailPath).delete() }
        faceGalleryFile.delete()
    }

    private fun queryDisplayName(uri: Uri): String? {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) return cursor.getString(idx)
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/')
    }
}
