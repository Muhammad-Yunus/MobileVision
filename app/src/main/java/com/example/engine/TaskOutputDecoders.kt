package com.example.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import com.google.ai.edge.litert.TensorBuffer
import com.example.model.DetectionResult
import com.example.model.FaceEnrollment
import com.example.model.KeypointResult
import com.example.model.NormalizedBox
import com.example.model.OnnxModelMetadata
import com.example.model.TensorSpec
import com.example.model.VisionTaskMode
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DecodedInferenceOutput(
    val detections: List<DetectionResult>,
    val topClassification: String? = null,
    val primaryEmbedding: FloatArray? = null,
)

object TaskOutputDecoders {

    private val COCO_DEFAULT_LABELS = listOf(
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    )

    data class RawTensor(
        val name: String,
        val shape: LongArray,
        val data: FloatArray,
    )

    private class OutputScratch {
        val buffers = ArrayList<FloatArray>(4)
        var bestScores = FloatArray(0)
        var bestClasses = IntArray(0)

        fun obtainBuffer(index: Int, count: Int): FloatArray {
            while (buffers.size <= index) {
                buffers.add(FloatArray(0))
            }
            val current = buffers[index]
            if (current.size == count) {
                return current
            }
            val fresh = FloatArray(count)
            buffers[index] = fresh
            return fresh
        }

        fun obtainAnchorScratch(numAnchors: Int): Pair<FloatArray, IntArray> {
            if (bestScores.size < numAnchors) {
                bestScores = FloatArray(numAnchors)
                bestClasses = IntArray(numAnchors)
            }
            return bestScores to bestClasses
        }
    }

    private val outputScratch = object : ThreadLocal<OutputScratch>() {
        override fun initialValue(): OutputScratch = OutputScratch()
    }

    fun extractTensors(result: OrtSession.Result): List<RawTensor> {
        val scratch = outputScratch.get()!!
        val list = ArrayList<RawTensor>(4)
        var idx = 0
        for (entry in result) {
            val tensor = entry.value as? OnnxTensor ?: continue
            val info = tensor.info
            val shape = info.shape
            val data = when (info.type) {
                OnnxJavaType.FLOAT -> {
                    val fb = tensor.floatBuffer
                    fb.rewind()
                    val count = fb.remaining()
                    scratch.obtainBuffer(idx, count).also { fb.get(it, 0, count) }
                }
                OnnxJavaType.INT64 -> {
                    val lb = tensor.longBuffer
                    lb.rewind()
                    val count = lb.remaining()
                    scratch.obtainBuffer(idx, count).also { out ->
                        for (i in 0 until count) out[i] = lb.get().toFloat()
                    }
                }
                OnnxJavaType.INT32 -> {
                    val ib = tensor.intBuffer
                    ib.rewind()
                    val count = ib.remaining()
                    scratch.obtainBuffer(idx, count).also { out ->
                        for (i in 0 until count) out[i] = ib.get().toFloat()
                    }
                }
                OnnxJavaType.UINT8 -> {
                    val bb = tensor.byteBuffer
                    bb.rewind()
                    val count = bb.remaining()
                    scratch.obtainBuffer(idx, count).also { out ->
                        for (i in 0 until count) out[i] = (bb.get().toInt() and 0xFF).toFloat()
                    }
                }
                OnnxJavaType.FLOAT16 -> {
                    val sb = tensor.shortBuffer
                    sb.rewind()
                    val count = sb.remaining()
                    scratch.obtainBuffer(idx, count).also { out ->
                        for (i in 0 until count) out[i] = halfBitsToFloat(sb.get().toInt() and 0xFFFF)
                    }
                }
                else -> FloatArray(0)
            }
            list.add(RawTensor(entry.key, shape, data))
            idx++
        }
        return list
    }

    fun extractLiteRtTensors(
        outputs: List<TensorBuffer>,
        outputSpecs: List<TensorSpec>,
    ): List<RawTensor> {
        val scratch = outputScratch.get()!!
        val list = ArrayList<RawTensor>(outputs.size)
        for (i in outputs.indices) {
            val buffer = outputs[i]
            val spec = outputSpecs.getOrNull(i)
            val shape = spec?.shape ?: longArrayOf()
            val name = spec?.name ?: "output_$i"
            val typeName = spec?.dataType ?: "FLOAT"
            val data = when (typeName) {
                "INT8" -> {
                    val raw = buffer.readInt8()
                    val scale = spec?.quantScale ?: 1f
                    val zp = spec?.quantZeroPoint ?: 0
                    scratch.obtainBuffer(i, raw.size).also { out ->
                        for (k in raw.indices) {
                            out[k] = (raw[k].toInt() - zp) * scale
                        }
                    }
                }
                "UINT8" -> {
                    val raw = buffer.readInt8()
                    val scale = spec?.quantScale ?: 1f
                    val zp = spec?.quantZeroPoint ?: 0
                    scratch.obtainBuffer(i, raw.size).also { out ->
                        for (k in raw.indices) {
                            out[k] = ((raw[k].toInt() and 0xFF) - zp) * scale
                        }
                    }
                }
                "INT32" -> {
                    val raw = buffer.readInt()
                    scratch.obtainBuffer(i, raw.size).also { out ->
                        for (k in raw.indices) out[k] = raw[k].toFloat()
                    }
                }
                "INT64" -> {
                    val raw = buffer.readLong()
                    scratch.obtainBuffer(i, raw.size).also { out ->
                        for (k in raw.indices) out[k] = raw[k].toFloat()
                    }
                }
                else -> buffer.readFloat()
            }
            list.add(RawTensor(name, shape, data))
        }
        return list
    }

    private fun halfBitsToFloat(hbits: Int): Float {
        var mant = hbits and 0x03FF
        var exp = hbits and 0x7C00
        if (exp == 0x7C00) {
            exp = 0x3FC00
        } else if (exp != 0) {
            exp += 0x1C000
            if (mant == 0 && exp > 0x1C400) {
                return java.lang.Float.intBitsToFloat(((hbits and 0x8000) shl 16) or (exp shl 13) or 0x3FF)
            }
        } else if (mant != 0) {
            exp = 0x1C400
            do {
                mant = mant shl 1
                exp -= 0x400
            } while ((mant and 0x400) == 0)
            mant = mant and 0x3FF
        }
        return java.lang.Float.intBitsToFloat(
            ((hbits and 0x8000) shl 16) or ((exp or mant) shl 13)
        )
    }

    fun decode(
        tensors: List<RawTensor>,
        metadata: OnnxModelMetadata,
        activeTask: VisionTaskMode,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
        enrolledFaces: List<FaceEnrollment>,
    ): DecodedInferenceOutput {
        if (tensors.isEmpty()) return DecodedInferenceOutput(emptyList())

        val labels = metadata.labels
        val hint = metadata.decoderHint.lowercase()

        // 1. Dedicated classification output [1, C]
        if (activeTask == VisionTaskMode.CLASSIFICATION || hint == "classification" ||
            (tensors.size == 1 && tensors[0].shape.size == 2 && tensors[0].shape[0] == 1L && tensors[0].shape[1] >= 2L && tensors[0].shape[1] <= 2000L && hint == "auto" && tensors[0].shape[1] != 6L && tensors[0].shape[1] != 7L)
        ) {
            val t = tensors[0]
            if (t.shape.size == 2 && t.data.isNotEmpty()) {
                val top = decodeClassification(t.data, labels.ifEmpty { COCO_DEFAULT_LABELS })
                return DecodedInferenceOutput(emptyList(), topClassification = top)
            }
        }

        // 2. Dedicated embedding output [1, D] e.g., 128/256/512-d vector
        if (hint == "face_embedding" || (tensors.size == 1 && tensors[0].shape.size == 2 && tensors[0].shape[0] == 1L && tensors[0].shape[1] in 64L..1024L && activeTask == VisionTaskMode.FACE_RECOGNITION && metadata.inputWidth <= 160)) {
            val vec = l2Normalize(tensors[0].data)
            val fullBox = NormalizedBox(0.18f, 0.15f, 0.82f, 0.85f)
            val match = matchEmbedding(vec, enrolledFaces)
            val det = DetectionResult(
                box = fullBox,
                label = match?.first ?: "Face",
                classId = 0,
                confidence = match?.second ?: 0.99f,
                matchedFaceName = match?.first,
                matchedFaceScore = match?.second,
                isEnrolledFace = match != null,
                embedding = vec,
            )
            return DecodedInferenceOutput(listOf(det), primaryEmbedding = vec)
        }

        // 3. Multi-tensor face/SSD outputs (e.g., UltraFace [scores, boxes] or SSD [boxes, classes, scores])
        if (tensors.size >= 2) {
            val multiDecoded = decodeMultiTensor(tensors, labels.ifEmpty { COCO_DEFAULT_LABELS }, transform, confThreshold, iouThreshold)
            if (multiDecoded != null) {
                return DecodedInferenceOutput(multiDecoded)
            }
        }

        val primary = tensors.maxByOrNull { it.data.size } ?: return DecodedInferenceOutput(emptyList())
        val shape = primary.shape

        // 4. End-to-end NMS exported YOLO [1, N, 6], [N, 6], [1, N, 7], or [N, 7]
        if ((shape.size == 3 && (shape[2] == 6L || shape[2] == 7L)) ||
            (shape.size == 2 && (shape[1] == 6L || shape[1] == 7L))
        ) {
            val n = if (shape.size == 3) shape[1].toInt() else shape[0].toInt()
            val stride = if (shape.size == 3) shape[2].toInt() else shape[1].toInt()
            val dets = decodeNmsExported(primary.data, n, stride, labels, transform, confThreshold)
            return DecodedInferenceOutput(dets)
        }

        // 5. YOLO 3D outputs: [1, C+4, N] (YOLOv8/v11) or [1, N, C+5] (YOLOv5/v7)
        if (shape.size == 3 && shape[0] == 1L) {
            val d1 = shape[1].toInt()
            val d2 = shape[2].toInt()

            val dets = if (d1 < d2 && d1 >= 5) {
                // Transposed [1, 4+C, N] or pose [1, 56, N]
                if ((activeTask == VisionTaskMode.POSE_ESTIMATION || hint == "pose") && d1 == 56) {
                    decodeYoloV8PoseTransposed(primary.data, d1, d2, transform, confThreshold, iouThreshold)
                } else {
                    decodeYoloV8Transposed(primary.data, d1, d2, labels, transform, confThreshold, iouThreshold)
                }
            } else if (d2 >= 5) {
                // Row-major [1, N, 4+C] or [1, N, 5+C]
                if ((activeTask == VisionTaskMode.POSE_ESTIMATION || hint == "pose") && d2 == 56) {
                    decodeYoloV8PoseRowMajor(primary.data, d1, d2, transform, confThreshold, iouThreshold)
                } else {
                    decodeYoloRowMajor(primary.data, d1, d2, hint, labels, transform, confThreshold, iouThreshold)
                }
            } else {
                emptyList()
            }
            return DecodedInferenceOutput(dets)
        }

        return DecodedInferenceOutput(emptyList())
    }

    private fun decodeClassification(logits: FloatArray, labels: List<String>): String {
        var maxVal = Float.NEGATIVE_INFINITY
        var maxIdx = 0
        for (i in logits.indices) {
            if (logits[i] > maxVal) {
                maxVal = logits[i]
                maxIdx = i
            }
        }
        var sumExp = 0.0
        for (v in logits) {
            sumExp += exp((v - maxVal).toDouble())
        }
        val prob = (1.0 / sumExp).toFloat().coerceIn(0f, 1f)
        val label = labels.getOrElse(maxIdx) { "Class #$maxIdx" }
        return "$label (${(prob * 100).toInt()}%)"
    }

    private fun resolveLabelsForClassCount(provided: List<String>, numClasses: Int): List<String> =
        when {
            provided.isNotEmpty() -> provided
            numClasses == COCO_DEFAULT_LABELS.size -> COCO_DEFAULT_LABELS
            else -> emptyList()
        }

    private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

    private fun decodeNmsExported(
        data: FloatArray,
        n: Int,
        stride: Int,
        labels: List<String>,
        transform: LetterboxTransform,
        confThreshold: Float,
    ): List<DetectionResult> {
        val effectiveLabels = labels.ifEmpty { COCO_DEFAULT_LABELS }
        val results = mutableListOf<DetectionResult>()
        val isSevenCol = stride == 7
        // Scan all rows up to n for coordinate scale (in case leading rows are empty)
        var maxCoord = 0f
        for (i in 0 until n) {
            val b = i * stride
            if (b + stride - 1 >= data.size) break
            val offset = if (isSevenCol) 1 else 0
            maxCoord = max(maxCoord, data[b + offset])
            maxCoord = max(maxCoord, data[b + offset + 1])
            maxCoord = max(maxCoord, data[b + offset + 2])
            maxCoord = max(maxCoord, data[b + offset + 3])
        }
        val isNorm = maxCoord <= 1.5f

        for (i in 0 until n) {
            val base = i * stride
            if (base + stride - 1 >= data.size) break
            val offset = if (isSevenCol) 1 else 0
            val x1 = data[base + offset]
            val y1 = data[base + offset + 1]
            val x2 = data[base + offset + 2]
            val y2 = data[base + offset + 3]
            val score: Float
            val clsIdx: Int
            if (isSevenCol) {
                val c5 = data[base + 5]
                val c6 = data[base + 6]
                if (c5 <= 1.0f && c6 >= 0f) {
                    score = c5
                    clsIdx = c6.toInt().coerceAtLeast(0)
                } else {
                    score = c6
                    clsIdx = c5.toInt().coerceAtLeast(0)
                }
            } else {
                score = data[base + 4]
                clsIdx = data[base + 5].toInt().coerceAtLeast(0)
            }
            if (score < confThreshold) continue
            val box = mapCornersToNormalizedBox(x1, y1, x2, y2, isNorm, transform)
            if (box.width <= 0.005f || box.height <= 0.005f) continue
            results.add(
                DetectionResult(
                    box = box,
                    label = effectiveLabels.getOrElse(clsIdx) { "class_$clsIdx" },
                    classId = clsIdx,
                    confidence = score.coerceIn(0f, 1f),
                )
            )
        }
        return results
    }

    private fun decodeYoloV8Transposed(
        data: FloatArray,
        channels: Int,
        numAnchors: Int,
        labels: List<String>,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
    ): List<DetectionResult> {
        val numClasses = channels - 4
        if (numClasses <= 0 || data.size < channels * numAnchors) return emptyList()
        val effectiveLabels = resolveLabelsForClassCount(labels, numClasses)

        // Detect normalized coords vs pixel coords AND logit vs probability scores across strided FPN anchors
        var maxCoord = 0f
        var needsSigmoid = false
        val step = max(1, numAnchors / 64)
        var aSample = 0
        while (aSample < numAnchors) {
            maxCoord = max(maxCoord, data[aSample])
            maxCoord = max(maxCoord, data[numAnchors + aSample])
            maxCoord = max(maxCoord, data[numAnchors * 2 + aSample])
            maxCoord = max(maxCoord, data[numAnchors * 3 + aSample])
            if (!needsSigmoid) {
                for (c in 0 until numClasses) {
                    val raw = data[(4 + c) * numAnchors + aSample]
                    if (raw < -0.05f || raw > 1.05f) {
                        needsSigmoid = true
                        break
                    }
                }
            }
            aSample += step
        }
        val isNorm = maxCoord <= 1.5f

        // Cache-friendly sequential pass: scan [class][anchor] sequentially instead of striding
        // 8,400 elements across 80 classes per anchor (avoids ~672k L1 cache misses/frame).
        val (bestScores, bestClasses) = outputScratch.get()!!.obtainAnchorScratch(numAnchors)
        System.arraycopy(data, 4 * numAnchors, bestScores, 0, numAnchors)
        java.util.Arrays.fill(bestClasses, 0, numAnchors, 0)
        for (c in 1 until numClasses) {
            val rowBase = (4 + c) * numAnchors
            for (a in 0 until numAnchors) {
                val s = data[rowBase + a]
                if (s > bestScores[a]) {
                    bestScores[a] = s
                    bestClasses[a] = c
                }
            }
        }

        // Since sigmoid is monotonically increasing, filter anchors before calling exp() or reading bboxes
        val rawThreshold = if (needsSigmoid) {
            val clamped = confThreshold.coerceIn(0.001f, 0.999f)
            kotlin.math.ln(clamped / (1f - clamped))
        } else {
            confThreshold
        }

        val candidates = mutableListOf<DetectionResult>()
        for (a in 0 until numAnchors) {
            val rawBest = bestScores[a]
            if (rawBest < rawThreshold) continue
            val finalScore = if (needsSigmoid) sigmoid(rawBest) else rawBest
            if (finalScore < confThreshold) continue

            val cx = data[a]
            val cy = data[numAnchors + a]
            val w = data[numAnchors * 2 + a]
            val h = data[numAnchors * 3 + a]
            val box = mapCenterWhToNormalizedBox(cx, cy, w, h, isNorm, transform)
            if (box.width <= 0.005f || box.height <= 0.005f) continue

            val bestClass = bestClasses[a]
            candidates.add(
                DetectionResult(
                    box = box,
                    label = effectiveLabels.getOrElse(bestClass) { "class_$bestClass" },
                    classId = bestClass,
                    confidence = finalScore.coerceIn(0f, 1f),
                )
            )
        }
        return applyNms(candidates, iouThreshold)
    }

    private fun decodeYoloRowMajor(
        data: FloatArray,
        numAnchors: Int,
        stride: Int,
        hint: String,
        labels: List<String>,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
    ): List<DetectionResult> {
        if (data.size < numAnchors * stride) return emptyList()
        val hasObjectness = hint == "yolo_v5" || (labels.isNotEmpty() && stride == labels.size + 5) || stride == 85
        val classOffset = if (hasObjectness) 5 else 4
        val numClasses = stride - classOffset
        if (numClasses <= 0) return emptyList()
        val effectiveLabels = resolveLabelsForClassCount(labels, numClasses)

        val isNorm = isNormalizedCoords(data, numAnchors, stride, min(numAnchors, 64))
        var needsSigmoid = false
        for (i in 0 until min(numAnchors, 64)) {
            val base = i * stride
            for (c in 0 until numClasses) {
                val raw = data[base + classOffset + c]
                if (raw < -0.05f || raw > 1.05f) {
                    needsSigmoid = true
                    break
                }
            }
            if (needsSigmoid) break
        }
        val candidates = mutableListOf<DetectionResult>()

        for (i in 0 until numAnchors) {
            val base = i * stride
            val rawObj = if (hasObjectness) data[base + 4] else 1f
            val objConf = if (hasObjectness && needsSigmoid) sigmoid(rawObj) else rawObj
            if (hasObjectness && objConf < confThreshold) continue

            var bestClassScore = Float.NEGATIVE_INFINITY
            var bestClass = 0
            for (c in 0 until numClasses) {
                val s = data[base + classOffset + c]
                if (s > bestClassScore) {
                    bestClassScore = s
                    bestClass = c
                }
            }
            val clsProb = if (needsSigmoid) sigmoid(bestClassScore) else bestClassScore
            val score = if (hasObjectness) objConf * clsProb else clsProb
            if (score < confThreshold) continue

            val cx = data[base]
            val cy = data[base + 1]
            val w = data[base + 2]
            val h = data[base + 3]
            val box = mapCenterWhToNormalizedBox(cx, cy, w, h, isNorm, transform)
            if (box.width <= 0.005f || box.height <= 0.005f) continue

            candidates.add(
                DetectionResult(
                    box = box,
                    label = effectiveLabels.getOrElse(bestClass) { "class_$bestClass" },
                    classId = bestClass,
                    confidence = score.coerceIn(0f, 1f),
                )
            )
        }
        return applyNms(candidates, iouThreshold)
    }

    private fun decodeYoloV8PoseTransposed(
        data: FloatArray,
        channels: Int,
        numAnchors: Int,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
    ): List<DetectionResult> {
        if (channels < 56 || data.size < channels * numAnchors) return emptyList()
        var maxCoord = 0f
        for (a in 0 until min(numAnchors, 48)) {
            maxCoord = max(maxCoord, data[a])
            maxCoord = max(maxCoord, data[numAnchors + a])
        }
        val isNorm = maxCoord <= 1.5f
        val candidates = mutableListOf<DetectionResult>()

        for (a in 0 until numAnchors) {
            val conf = data[4 * numAnchors + a]
            if (conf < confThreshold) continue
            val cx = data[a]
            val cy = data[numAnchors + a]
            val w = data[numAnchors * 2 + a]
            val h = data[numAnchors * 3 + a]
            val box = mapCenterWhToNormalizedBox(cx, cy, w, h, isNorm, transform)
            val kps = ArrayList<KeypointResult>(17)
            for (k in 0 until 17) {
                val kx = data[(5 + k * 3) * numAnchors + a]
                val ky = data[(5 + k * 3 + 1) * numAnchors + a]
                val kc = data[(5 + k * 3 + 2) * numAnchors + a]
                val nx = if (isNorm) transform.modelNormalizedToNormalizedX(kx) else transform.modelPixelToNormalizedX(kx)
                val ny = if (isNorm) transform.modelNormalizedToNormalizedY(ky) else transform.modelPixelToNormalizedY(ky)
                kps.add(KeypointResult(nx, ny, kc))
            }
            candidates.add(
                DetectionResult(
                    box = box,
                    label = "person",
                    classId = 0,
                    confidence = conf.coerceIn(0f, 1f),
                    keypoints = kps,
                )
            )
        }
        return applyNms(candidates, iouThreshold)
    }

    private fun decodeYoloV8PoseRowMajor(
        data: FloatArray,
        numAnchors: Int,
        stride: Int,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
    ): List<DetectionResult> {
        if (stride < 56 || data.size < numAnchors * stride) return emptyList()
        val isNorm = isNormalizedCoords(data, numAnchors, stride, min(numAnchors, 48))
        val candidates = mutableListOf<DetectionResult>()
        for (i in 0 until numAnchors) {
            val base = i * stride
            val conf = data[base + 4]
            if (conf < confThreshold) continue
            val box = mapCenterWhToNormalizedBox(
                data[base], data[base + 1], data[base + 2], data[base + 3], isNorm, transform
            )
            val kps = ArrayList<KeypointResult>(17)
            for (k in 0 until 17) {
                val kb = base + 5 + k * 3
                val kx = data[kb]
                val ky = data[kb + 1]
                val kc = data[kb + 2]
                val nx = if (isNorm) transform.modelNormalizedToNormalizedX(kx) else transform.modelPixelToNormalizedX(kx)
                val ny = if (isNorm) transform.modelNormalizedToNormalizedY(ky) else transform.modelPixelToNormalizedY(ky)
                kps.add(KeypointResult(nx, ny, kc))
            }
            candidates.add(
                DetectionResult(
                    box = box,
                    label = "person",
                    classId = 0,
                    confidence = conf.coerceIn(0f, 1f),
                    keypoints = kps,
                )
            )
        }
        return applyNms(candidates, iouThreshold)
    }

    private fun decodeMultiTensor(
        tensors: List<RawTensor>,
        labels: List<String>,
        transform: LetterboxTransform,
        confThreshold: Float,
        iouThreshold: Float,
    ): List<DetectionResult>? {
        val boxTensor = tensors.firstOrNull {
            it.shape.isNotEmpty() && it.shape.last() == 4L &&
                (it.name.contains("box", true) || it.shape.size == 3)
        } ?: return null

        val n = if (boxTensor.shape.size == 3) boxTensor.shape[1].toInt() else boxTensor.shape[0].toInt()
        if (n <= 0 || boxTensor.data.size < n * 4) return null

        val scoreTensor = tensors.firstOrNull {
            it !== boxTensor && (it.name.contains("score", true) || it.name.contains("conf", true) ||
                (it.shape.size == 3 && it.shape[1] == n.toLong()))
        } ?: return null

        val classTensor = tensors.firstOrNull {
            it !== boxTensor && it !== scoreTensor &&
                (it.name.contains("class", true) || it.name.contains("label", true))
        }

        val isNorm = isNormalizedCoords(boxTensor.data, n, 4, min(n, 32))
        val scoreStride = if (scoreTensor.shape.size >= 2 && scoreTensor.data.size >= n) {
            (scoreTensor.data.size / n).coerceAtLeast(1)
        } else 1

        val candidates = mutableListOf<DetectionResult>()
        for (i in 0 until n) {
            var bestScore = 0f
            var bestClass = 0
            if (scoreStride == 1) {
                bestScore = scoreTensor.data[i]
                bestClass = classTensor?.data?.getOrNull(i)?.toInt() ?: 0
            } else {
                // UltraFace [1, N, 2] -> class 1 is face; or [1, N, C]
                val startC = if (scoreStride == 2) 1 else 0
                for (c in startC until scoreStride) {
                    val s = scoreTensor.data[i * scoreStride + c]
                    if (s > bestScore) {
                        bestScore = s
                        bestClass = c
                    }
                }
            }
            if (bestScore < confThreshold) continue
            val bBase = i * 4
            val box = mapCornersToNormalizedBox(
                boxTensor.data[bBase],
                boxTensor.data[bBase + 1],
                boxTensor.data[bBase + 2],
                boxTensor.data[bBase + 3],
                isNorm,
                transform,
            )
            if (box.width <= 0.005f || box.height <= 0.005f) continue
            val label = if (scoreStride == 2 && labels === COCO_DEFAULT_LABELS) {
                "face"
            } else {
                labels.getOrElse(bestClass) { "obj_$bestClass" }
            }
            candidates.add(
                DetectionResult(
                    box = box,
                    label = label,
                    classId = bestClass,
                    confidence = bestScore.coerceIn(0f, 1f),
                )
            )
        }
        return applyNms(candidates, iouThreshold)
    }

    private fun isNormalizedCoords(data: FloatArray, n: Int, stride: Int, checkCount: Int): Boolean {
        var maxV = 0f
        for (i in 0 until checkCount) {
            val b = i * stride
            if (b + 3 >= data.size) break
            maxV = max(maxV, data[b])
            maxV = max(maxV, data[b + 1])
            maxV = max(maxV, data[b + 2])
            maxV = max(maxV, data[b + 3])
        }
        return maxV <= 1.5f
    }

    private fun mapCenterWhToNormalizedBox(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        isNorm: Boolean,
        transform: LetterboxTransform,
    ): NormalizedBox {
        val x1 = cx - w * 0.5f
        val y1 = cy - h * 0.5f
        val x2 = cx + w * 0.5f
        val y2 = cy + h * 0.5f
        return mapCornersToNormalizedBox(x1, y1, x2, y2, isNorm, transform)
    }

    private fun mapCornersToNormalizedBox(
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        isNorm: Boolean,
        transform: LetterboxTransform,
    ): NormalizedBox {
        val nx1 = if (isNorm) transform.modelNormalizedToNormalizedX(x1) else transform.modelPixelToNormalizedX(x1)
        val ny1 = if (isNorm) transform.modelNormalizedToNormalizedY(y1) else transform.modelPixelToNormalizedY(y1)
        val nx2 = if (isNorm) transform.modelNormalizedToNormalizedX(x2) else transform.modelPixelToNormalizedX(x2)
        val ny2 = if (isNorm) transform.modelNormalizedToNormalizedY(y2) else transform.modelPixelToNormalizedY(y2)
        return NormalizedBox(
            left = min(nx1, nx2).coerceIn(0f, 1f),
            top = min(ny1, ny2).coerceIn(0f, 1f),
            right = max(nx1, nx2).coerceIn(0f, 1f),
            bottom = max(ny1, ny2).coerceIn(0f, 1f),
        )
    }

    fun applyNms(detections: List<DetectionResult>, iouThreshold: Float): List<DetectionResult> {
        if (detections.size <= 1) return detections
        val sorted = detections.sortedByDescending { it.confidence }
        val kept = mutableListOf<DetectionResult>()
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            kept.add(a)
            if (kept.size >= 60) break
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                val b = sorted[j]
                if (a.classId == b.classId && computeIoU(a.box, b.box) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    fun computeIoU(a: NormalizedBox, b: NormalizedBox): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        val interArea = max(0f, interR - interL) * max(0f, interB - interT)
        if (interArea <= 0f) return 0f
        val unionArea = a.width * a.height + b.width * b.height - interArea
        return if (unionArea <= 1e-6f) 0f else interArea / unionArea
    }

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) sumSq += (v * v)
        val inv = if (sumSq > 1e-8) (1.0 / sqrt(sumSq)).toFloat() else 1f
        return FloatArray(vec.size) { vec[it] * inv }
    }

    fun cosineSimilarity(a: FloatArray, b: List<Float>): Float {
        val len = min(a.size, b.size)
        if (len == 0) return 0f
        var dot = 0f
        var na = 0f
        var nb = 0f
        for (i in 0 until len) {
            val va = a[i]
            val vb = b[i]
            dot += va * vb
            na += va * va
            nb += vb * vb
        }
        val denom = sqrt(na * nb)
        return if (denom > 1e-6f) (dot / denom).coerceIn(-1f, 1f) else 0f
    }

    fun matchEmbedding(
        embedding: FloatArray,
        enrolledFaces: List<FaceEnrollment>,
        minSimilarity: Float = 0.52f,
    ): Pair<String, Float>? {
        var bestName: String? = null
        var bestScore = -1f
        for (face in enrolledFaces) {
            val sim = cosineSimilarity(embedding, face.embedding)
            if (sim > bestScore) {
                bestScore = sim
                bestName = face.name
            }
        }
        return if (bestName != null && bestScore >= minSimilarity) {
            bestName to bestScore.coerceIn(0f, 1f)
        } else {
            null
        }
    }
}
