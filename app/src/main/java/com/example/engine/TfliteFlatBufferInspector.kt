package com.example.engine

import com.example.model.TensorSpec
import java.io.ByteArrayInputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.zip.ZipInputStream

data class TfliteModelInspection(
    val description: String?,
    val inputs: List<TensorSpec>,
    val outputs: List<TensorSpec>,
    val embeddedLabels: List<String>,
    val embeddedTask: String?,
)

/**
 * Pure-Kotlin TFLite FlatBuffer (`TFL3`) schema inspector.
 * Extracts exact SubGraph[0] input/output tensor names, shapes, element types, affine quantization
 * parameters (`scale`, `zero_point`), and embedded Ultralytics/TFLite metadata labels without
 * needing extra metadata dependencies or instantiating `Interpreter`.
 */
object TfliteFlatBufferInspector {

    // TFLite schema.fbs TensorType enum
    private const val TENSOR_FLOAT32 = 0
    private const val TENSOR_FLOAT16 = 1
    private const val TENSOR_INT32 = 2
    private const val TENSOR_UINT8 = 3
    private const val TENSOR_INT64 = 4
    private const val TENSOR_STRING = 5
    private const val TENSOR_BOOL = 6
    private const val TENSOR_INT16 = 7
    private const val TENSOR_COMPLEX64 = 8
    private const val TENSOR_INT8 = 9

    fun inspect(file: File): TfliteModelInspection {
        require(file.exists() && file.length() > 16L) {
            "TFLite model missing or too small: ${file.name}"
        }
        RandomAccessFile(file, "r").use { raf ->
            val mapped = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, raf.length())
            return inspect(mapped)
        }
    }

    fun inspect(bytes: ByteArray): TfliteModelInspection =
        inspect(ByteBuffer.wrap(bytes))

    fun inspect(buffer: ByteBuffer): TfliteModelInspection {
        val buf = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        if (buf.capacity() < 16) {
            throw IllegalArgumentException("Invalid TFLite file: shorter than FlatBuffer header.")
        }
        val magic0 = buf.get(4).toInt() and 0xFF
        val magic1 = buf.get(5).toInt() and 0xFF
        val magic2 = buf.get(6).toInt() and 0xFF
        val magic3 = buf.get(7).toInt() and 0xFF
        if (magic0 != 'T'.code || magic1 != 'F'.code || magic2 != 'L'.code || magic3 != '3'.code) {
            throw IllegalArgumentException("Invalid TFLite header (missing TFL3 identifier).")
        }

        val root = buf.getInt(0)
        if (root <= 0 || root >= buf.capacity()) {
            throw IllegalArgumentException("Corrupt TFLite root table offset.")
        }

        val description = readStringField(buf, root, 3)

        // Subgraphs vector is field 2 on Model
        val subgraphsVec = readVectorAddr(buf, root, 2)
            ?: throw IllegalStateException("TFLite model has no subgraphs.")
        val sgCount = buf.getInt(subgraphsVec)
        if (sgCount <= 0) {
            throw IllegalStateException("TFLite model has 0 subgraphs.")
        }
        val sg0 = readIndirectTableAt(buf, subgraphsVec + 4)

        val tensorsVec = readVectorAddr(buf, sg0, 0)
            ?: throw IllegalStateException("TFLite subgraph[0] has no tensors.")
        val tensorCount = buf.getInt(tensorsVec)

        val inputsIdx = readIntVector(buf, sg0, 1)
        val outputsIdx = readIntVector(buf, sg0, 2)

        val inputs = buildList {
            for (idx in inputsIdx) {
                if (idx in 0 until tensorCount) {
                    val tAddr = readIndirectTableAt(buf, tensorsVec + 4 + idx * 4)
                    add(readTensorSpec(buf, tAddr, fallbackName = "input_$idx"))
                }
            }
        }
        val outputs = buildList {
            for (idx in outputsIdx) {
                if (idx in 0 until tensorCount) {
                    val tAddr = readIndirectTableAt(buf, tensorsVec + 4 + idx * 4)
                    add(readTensorSpec(buf, tAddr, fallbackName = "output_$idx"))
                }
            }
        }

        val (labels, task) = extractEmbeddedMetadata(buf, root)

        return TfliteModelInspection(
            description = description,
            inputs = inputs,
            outputs = outputs,
            embeddedLabels = labels,
            embeddedTask = task,
        )
    }

    private fun readTensorSpec(buf: ByteBuffer, tensorTable: Int, fallbackName: String): TensorSpec {
        val rawShape = readIntVector(buf, tensorTable, 0)
        val shape = LongArray(rawShape.size) { i -> rawShape[i].toLong() }
        val typeByte = readByteField(buf, tensorTable, 1, TENSOR_FLOAT32)
        val name = readStringField(buf, tensorTable, 3)?.takeIf { it.isNotBlank() } ?: fallbackName

        var quantScale = 1f
        var quantZeroPoint = 0
        val quantAddr = readTableField(buf, tensorTable, 4)
        if (quantAddr != null) {
            val scales = readFloatVector(buf, quantAddr, 2)
            val zps = readLongVector(buf, quantAddr, 3)
            if (scales.isNotEmpty() && scales[0] != 0f) {
                quantScale = scales[0]
            }
            if (zps.isNotEmpty()) {
                quantZeroPoint = zps[0].toInt()
            }
        }

        return TensorSpec(
            name = name,
            shape = shape,
            dataType = mapTensorTypeName(typeByte),
            quantScale = quantScale,
            quantZeroPoint = quantZeroPoint,
        )
    }

    private fun mapTensorTypeName(typeCode: Int): String = when (typeCode) {
        TENSOR_FLOAT32 -> "FLOAT"
        TENSOR_FLOAT16 -> "FLOAT16"
        TENSOR_INT32 -> "INT32"
        TENSOR_UINT8 -> "UINT8"
        TENSOR_INT64 -> "INT64"
        TENSOR_STRING -> "STRING"
        TENSOR_BOOL -> "BOOL"
        TENSOR_INT16 -> "INT16"
        TENSOR_COMPLEX64 -> "COMPLEX64"
        TENSOR_INT8 -> "INT8"
        else -> "FLOAT"
    }

    private fun extractEmbeddedMetadata(buf: ByteBuffer, root: Int): Pair<List<String>, String?> {
        val metaVec = readVectorAddr(buf, root, 6) ?: return emptyList<String>() to null
        val buffersVec = readVectorAddr(buf, root, 4) ?: return emptyList<String>() to null
        val metaCount = buf.getInt(metaVec)
        val bufCount = buf.getInt(buffersVec)

        var labels = emptyList<String>()
        var task: String? = null

        for (i in 0 until metaCount) {
            val metaTable = readIndirectTableAt(buf, metaVec + 4 + i * 4)
            val metaName = readStringField(buf, metaTable, 0).orEmpty()
            val bufIdx = readIntField(buf, metaTable, 1, -1)
            if (bufIdx !in 0 until bufCount) continue
            val bufferTable = readIndirectTableAt(buf, buffersVec + 4 + bufIdx * 4)
            val dataVec = readVectorAddr(buf, bufferTable, 0) ?: continue
            val byteLen = buf.getInt(dataVec)
            if (byteLen <= 0 || byteLen > 2_000_000) continue
            val rawBytes = ByteArray(byteLen)
            val slice = buf.duplicate()
            slice.position(dataVec + 4)
            slice.get(rawBytes, 0, byteLen)

            // Ultralytics or TFLite Metadata Writer embeds labels.txt / metadata.json inside ZIP-appended metadata
            if (rawBytes.size >= 4 && rawBytes[0] == 'P'.code.toByte() && rawBytes[1] == 'K'.code.toByte()) {
                runCatching {
                    ZipInputStream(ByteArrayInputStream(rawBytes)).use { zis ->
                        var entry = zis.nextEntry
                        while (entry != null) {
                            val eName = entry.name.lowercase()
                            if (eName.endsWith(".txt") || eName.contains("label")) {
                                val text = zis.readBytes().decodeToString()
                                val parsed = text.lines().map { it.trim() }.filter { it.isNotEmpty() }
                                if (parsed.isNotEmpty() && labels.isEmpty()) {
                                    labels = parsed
                                }
                            } else if (eName.endsWith(".json")) {
                                val text = zis.readBytes().decodeToString()
                                if (labels.isEmpty()) {
                                    labels = parseUltralyticsNamesJson(text)
                                }
                                if (task == null) {
                                    Regex(""""task"\s*:\s*"([^"]+)"""").find(text)?.let {
                                        task = it.groupValues[1]
                                    }
                                }
                            }
                            entry = zis.nextEntry
                        }
                    }
                }
            } else if (metaName.contains("label", ignoreCase = true) || metaName.contains("names", ignoreCase = true)) {
                val text = rawBytes.decodeToString()
                val parsedJson = parseUltralyticsNamesJson(text)
                if (parsedJson.isNotEmpty()) {
                    labels = parsedJson
                } else {
                    val lines = text.lines().map { it.trim() }.filter { it.isNotEmpty() }
                    if (lines.isNotEmpty()) labels = lines
                }
            }
        }
        return labels to task
    }

    private fun parseUltralyticsNamesJson(raw: String): List<String> {
        val indexedRegex = Regex("""["']?(\d+)["']?\s*:\s*['"]([^'"]+)['"]""")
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
        return emptyList()
    }

    // ---- FlatBuffer low-level primitives ----

    private fun fieldOffset(buf: ByteBuffer, table: Int, fieldIndex: Int): Int {
        val vtableRel = buf.getInt(table)
        val vtable = table - vtableRel
        if (vtable < 0 || vtable + 4 > buf.capacity()) return 0
        val vtableSize = buf.getShort(vtable).toInt() and 0xFFFF
        val slotOffset = 4 + fieldIndex * 2
        if (slotOffset + 2 > vtableSize) return 0
        val fieldRel = buf.getShort(vtable + slotOffset).toInt() and 0xFFFF
        return if (fieldRel == 0) 0 else table + fieldRel
    }

    private fun readIndirectTableAt(buf: ByteBuffer, offsetAddr: Int): Int =
        offsetAddr + buf.getInt(offsetAddr)

    private fun readTableField(buf: ByteBuffer, table: Int, fieldIndex: Int): Int? {
        val addr = fieldOffset(buf, table, fieldIndex)
        if (addr == 0) return null
        return addr + buf.getInt(addr)
    }

    private fun readByteField(buf: ByteBuffer, table: Int, fieldIndex: Int, default: Int): Int {
        val addr = fieldOffset(buf, table, fieldIndex)
        return if (addr == 0) default else (buf.get(addr).toInt() and 0xFF)
    }

    private fun readIntField(buf: ByteBuffer, table: Int, fieldIndex: Int, default: Int): Int {
        val addr = fieldOffset(buf, table, fieldIndex)
        return if (addr == 0) default else buf.getInt(addr)
    }

    private fun readStringField(buf: ByteBuffer, table: Int, fieldIndex: Int): String? {
        val addr = fieldOffset(buf, table, fieldIndex)
        if (addr == 0) return null
        val strAddr = addr + buf.getInt(addr)
        val len = buf.getInt(strAddr)
        if (len < 0 || strAddr + 4 + len > buf.capacity()) return null
        val bytes = ByteArray(len)
        val slice = buf.duplicate()
        slice.position(strAddr + 4)
        slice.get(bytes, 0, len)
        return bytes.decodeToString()
    }

    private fun readVectorAddr(buf: ByteBuffer, table: Int, fieldIndex: Int): Int? {
        val addr = fieldOffset(buf, table, fieldIndex)
        if (addr == 0) return null
        return addr + buf.getInt(addr)
    }

    private fun readIntVector(buf: ByteBuffer, table: Int, fieldIndex: Int): IntArray {
        val vec = readVectorAddr(buf, table, fieldIndex) ?: return IntArray(0)
        val len = buf.getInt(vec)
        if (len <= 0 || vec + 4 + len * 4 > buf.capacity()) return IntArray(0)
        return IntArray(len) { i -> buf.getInt(vec + 4 + i * 4) }
    }

    private fun readFloatVector(buf: ByteBuffer, table: Int, fieldIndex: Int): FloatArray {
        val vec = readVectorAddr(buf, table, fieldIndex) ?: return FloatArray(0)
        val len = buf.getInt(vec)
        if (len <= 0 || vec + 4 + len * 4 > buf.capacity()) return FloatArray(0)
        return FloatArray(len) { i -> buf.getFloat(vec + 4 + i * 4) }
    }

    private fun readLongVector(buf: ByteBuffer, table: Int, fieldIndex: Int): LongArray {
        val vec = readVectorAddr(buf, table, fieldIndex) ?: return LongArray(0)
        val len = buf.getInt(vec)
        if (len <= 0 || vec + 4 + len * 8 > buf.capacity()) return LongArray(0)
        return LongArray(len) { i -> buf.getLong(vec + 4 + i * 8) }
    }
}
