package com.example.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import com.example.model.DetectionResult
import com.example.model.FaceEnrollment
import com.example.model.KeypointResult
import com.example.model.NormalizedBox
import com.example.model.OnnxModelMetadata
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

    fun extractTensors(result: OrtSession.Result): List<RawTensor> {
        val list = mutableListOf<RawTensor>()
        for (entry in result) {
            val tensor = entry.value as? OnnxTensor ?: continue
            val info = tensor.info
            val shape = info.shape
            val data = when (info.type) {
                OnnxJavaType.FLOAT -> {
                    val fb = tensor.floatBuffer
                    fb.rewind()
                    FloatArray(fb.remaining()).also { fb.get(it) }
                }
                OnnxJavaType.INT64 -> {
                    val lb = tensor.longBuffer
                    lb.rewind()
                    FloatArray(lb.remaining()) { lb.get().toFloat() }
                }
                OnnxJavaType.INT32 -> {
                    val ib = tensor.intBuffer
                    ib.rewind()
                    FloatArray(ib.remaining()) { ib.get().toFloat() }
                }
                OnnxJavaType.UINT8 -> {
                    val bb = tensor.byteBuffer
                    bb.rewind()
                    FloatArray(bb.remaining()) { (bb.get().toInt() and 0xFF).toFloat() }
                }
                else -> FloatArray(0)
            }
            list.add(RawTensor(entry.key, shape, data))
        }
        return list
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

        val labels = metadata.labels.ifEmpty { COCO_DEFAULT_LABELS }
        val hint = metadata.decoderHint.lowercase()

        // 1. Dedicated classification output [1, C]
        if (activeTask == VisionTaskMode.CLASSIFICATION || hint == "classification" ||
            (tensors.size == 1 && tensors[0].shape.size == 2 && tensors[0].shape[0] == 1L && tensors[0].shape[1] >= 2L && tensors[0].shape[1] <= 2000L && hint == "auto" && tensors[0].shape[1] != 6L)
        ) {
            val t = tensors[0]
            if (t.shape.size == 2 && t.data.isNotEmpty()) {
                val top = decodeClassification(t.data, labels)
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
            val multiDecoded = decodeMultiTensor(tensors, labels, transform, confThreshold, iouThreshold)
            if (multiDecoded != null) {
                return DecodedInferenceOutput(multiDecoded)
            }
        }

        val primary = tensors.maxByOrNull { it.data.size } ?: return DecodedInferenceOutput(emptyList())
        val shape = primary.shape

        // 4. End-to-end NMS exported YOLO [1, N, 6] or [N, 6]
        if ((shape.size == 3 && shape[2] == 6L) || (shape.size == 2 && shape[1] == 6L)) {
            val n = if (shape.size == 3) shape[1].toInt() else shape[0].toInt()
            val dets = decodeNmsExported(primary.data, n, labels, transform, confThreshold)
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

    private fun decodeNmsExported(
        data: FloatArray,
        n: Int,
        labels: List<String>,
        transform: LetterboxTransform,
        confThreshold: Float,
    ): List<DetectionResult> {
        val results = mutableListOf<DetectionResult>()
        val isNorm = isNormalizedCoords(data, n, stride = 6, checkCount = min(n, 20))
        for (i in 0 until n) {
            val base = i * 6
            if (base + 5 >= data.size) break
            val score = data[base + 4]
            if (score < confThreshold) continue
            val classId = data[base + 5].toInt().coerceAtLeast(0)
            val x1 = data[base]
            val y1 = data[base + 1]
            val x2 = data[base + 2]
            val y2 = data[base + 3]
            val box = mapCornersToNormalizedBox(x1, y1, x2, y2, isNorm, transform)
            if (box.width <= 0.005f || box.height <= 0.005f) continue
            results.add(
                DetectionResult(
                    box = box,
                    label = labels.getOrElse(classId) { "obj_$classId" },
                    classId = classId,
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

        // Detect normalized coords vs pixel coords across sample anchors
        var maxCoord = 0f
        val sample = min(numAnchors, 64)
        for (a in 0 until sample) {
            maxCoord = max(maxCoord, data[a])
            maxCoord = max(maxCoord, data[numAnchors + a])
            maxCoord = max(maxCoord, data[numAnchors * 2 + a])
            maxCoord = max(maxCoord, data[numAnchors * 3 + a])
        }
        val isNorm = maxCoord <= 1.5f

        val candidates = mutableListOf<DetectionResult>()
        for (a in 0 until numAnchors) {
            var bestScore = -1f
            var bestClass = 0
            for (c in 0 until numClasses) {
                val score = data[(4 + c) * numAnchors + a]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestScore < confThreshold) continue

            val cx = data[a]
            val cy = data[numAnchors + a]
            val w = data[numAnchors * 2 + a]
            val h = data[numAnchors * 3 + a]
            val box = mapCenterWhToNormalizedBox(cx, cy, w, h, isNorm, transform)
            if (box.width <= 0.005f || box.height <= 0.005f) continue

            candidates.add(
                DetectionResult(
                    box = box,
                    label = labels.getOrElse(bestClass) { "class_$bestClass" },
                    classId = bestClass,
                    confidence = bestScore.coerceIn(0f, 1f),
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
        val hasObjectness = hint == "yolo_v5" || stride == labels.size + 5 || stride == 85
        val classOffset = if (hasObjectness) 5 else 4
        val numClasses = stride - classOffset
        if (numClasses <= 0) return emptyList()

        val isNorm = isNormalizedCoords(data, numAnchors, stride, min(numAnchors, 64))
        val candidates = mutableListOf<DetectionResult>()

        for (i in 0 until numAnchors) {
            val base = i * stride
            val objConf = if (hasObjectness) data[base + 4] else 1f
            if (hasObjectness && objConf < confThreshold) continue

            var bestClassScore = -1f
            var bestClass = 0
            for (c in 0 until numClasses) {
                val s = data[base + classOffset + c]
                if (s > bestClassScore) {
                    bestClassScore = s
                    bestClass = c
                }
            }
            val score = if (hasObjectness) objConf * bestClassScore else bestClassScore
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
                    label = labels.getOrElse(bestClass) { "class_$bestClass" },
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
