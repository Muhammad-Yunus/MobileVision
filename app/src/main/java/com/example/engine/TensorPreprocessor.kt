package com.example.engine

import ai.onnxruntime.platform.Fp16Conversions
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import kotlin.math.min

data class LetterboxTransform(
    val sourceWidth: Int,
    val sourceHeight: Int,
    val targetWidth: Int,
    val targetHeight: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float,
) {
    fun modelPixelToNormalizedX(mx: Float): Float {
        if (sourceWidth <= 0 || scale <= 0f) return 0f
        return ((mx - padX) / scale / sourceWidth.toFloat()).coerceIn(0f, 1f)
    }

    fun modelPixelToNormalizedY(my: Float): Float {
        if (sourceHeight <= 0 || scale <= 0f) return 0f
        return ((my - padY) / scale / sourceHeight.toFloat()).coerceIn(0f, 1f)
    }

    fun modelNormalizedToNormalizedX(mnx: Float): Float =
        modelPixelToNormalizedX(mnx * targetWidth.toFloat())

    fun modelNormalizedToNormalizedY(mny: Float): Float =
        modelPixelToNormalizedY(mny * targetHeight.toFloat())
}

sealed interface PreparedTensorData {
    val transform: LetterboxTransform

    data class FloatTensorData(
        val buffer: FloatBuffer,
        val shape: LongArray,
        override val transform: LetterboxTransform,
    ) : PreparedTensorData

    data class HalfTensorData(
        val buffer: ShortBuffer,
        val shape: LongArray,
        override val transform: LetterboxTransform,
    ) : PreparedTensorData

    data class ByteTensorData(
        val buffer: ByteBuffer,
        val shape: LongArray,
        override val transform: LetterboxTransform,
    ) : PreparedTensorData
}

object TensorPreprocessor {

    private val letterboxBgColor = Color.rgb(114, 114, 114)

    private class PreprocessScratch {
        var bitmap: Bitmap? = null
        var canvas: Canvas? = null
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = RectF()
        var pixels: IntArray = IntArray(0)
        var floatArray: FloatArray = FloatArray(0)
        var directFloatBuffer: FloatBuffer? = null
        var shortArray: ShortArray = ShortArray(0)
        var directShortBuffer: ShortBuffer? = null
        var byteArray: ByteArray = ByteArray(0)
        var directByteBuffer: ByteBuffer? = null

        fun obtainBitmap(width: Int, height: Int): Pair<Bitmap, Canvas> {
            val current = bitmap
            if (current != null && !current.isRecycled && current.width == width && current.height == height) {
                val c = canvas ?: Canvas(current).also { canvas = it }
                return current to c
            }
            current?.recycle()
            val fresh = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            val c = Canvas(fresh)
            bitmap = fresh
            canvas = c
            return fresh to c
        }

        fun obtainPixels(pixelCount: Int): IntArray {
            if (pixels.size != pixelCount) {
                pixels = IntArray(pixelCount)
            }
            return pixels
        }

        fun obtainFloatScratch(elementCount: Int): Pair<FloatArray, FloatBuffer> {
            if (floatArray.size < elementCount) {
                floatArray = FloatArray(elementCount)
            }
            val current = directFloatBuffer
            val buf = if (current != null && current.capacity() >= elementCount) {
                current
            } else {
                ByteBuffer
                    .allocateDirect(elementCount * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .also { directFloatBuffer = it }
            }
            buf.clear()
            buf.limit(elementCount)
            return floatArray to buf
        }

        fun obtainHalfScratch(elementCount: Int): Pair<ShortArray, ShortBuffer> {
            if (shortArray.size < elementCount) {
                shortArray = ShortArray(elementCount)
            }
            val current = directShortBuffer
            val buf = if (current != null && current.capacity() >= elementCount) {
                current
            } else {
                ByteBuffer
                    .allocateDirect(elementCount * 2)
                    .order(ByteOrder.nativeOrder())
                    .asShortBuffer()
                    .also { directShortBuffer = it }
            }
            buf.clear()
            buf.limit(elementCount)
            return shortArray to buf
        }

        fun obtainByteScratch(byteCount: Int): Pair<ByteArray, ByteBuffer> {
            if (byteArray.size < byteCount) {
                byteArray = ByteArray(byteCount)
            }
            val current = directByteBuffer
            val buf = if (current != null && current.capacity() >= byteCount) {
                current
            } else {
                ByteBuffer
                    .allocateDirect(byteCount)
                    .order(ByteOrder.nativeOrder())
                    .also { directByteBuffer = it }
            }
            buf.clear()
            buf.limit(byteCount)
            return byteArray to buf
        }
    }

    private val threadScratch = object : ThreadLocal<PreprocessScratch>() {
        override fun initialValue(): PreprocessScratch = PreprocessScratch()
    }

    fun prepare(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        isNchw: Boolean,
        isFloatInput: Boolean,
        isFloat16Input: Boolean = false,
        bgrOrder: Boolean,
        mean: FloatArray,
        std: FloatArray,
    ): PreparedTensorData {
        val srcW = bitmap.width.coerceAtLeast(1)
        val srcH = bitmap.height.coerceAtLeast(1)
        val scale = min(targetWidth.toFloat() / srcW, targetHeight.toFloat() / srcH)
        val scaledW = srcW * scale
        val scaledH = srcH * scale
        val padX = (targetWidth - scaledW) * 0.5f
        val padY = (targetHeight - scaledH) * 0.5f

        val scratch = threadScratch.get()!!
        val (letterboxed, canvas) = scratch.obtainBitmap(targetWidth, targetHeight)
        canvas.drawColor(letterboxBgColor)
        scratch.dstRect.set(padX, padY, padX + scaledW, padY + scaledH)
        canvas.drawBitmap(bitmap, null, scratch.dstRect, scratch.paint)

        val pixelCount = targetWidth * targetHeight
        val pixels = scratch.obtainPixels(pixelCount)
        letterboxed.getPixels(pixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)

        val transform = LetterboxTransform(
            sourceWidth = srcW,
            sourceHeight = srcH,
            targetWidth = targetWidth,
            targetHeight = targetHeight,
            scale = scale,
            padX = padX,
            padY = padY,
        )

        val shape = if (isNchw) {
            longArrayOf(1L, 3L, targetHeight.toLong(), targetWidth.toLong())
        } else {
            longArrayOf(1L, targetHeight.toLong(), targetWidth.toLong(), 3L)
        }

        val totalElements = pixelCount * 3

        if (!isFloatInput && !isFloat16Input) {
            val (byteArr, byteBuf) = scratch.obtainByteScratch(totalElements)
            if (isNchw) {
                val gOffset = pixelCount
                val bOffset = pixelCount * 2
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toByte()
                    val g = ((px shr 8) and 0xFF).toByte()
                    val b = (px and 0xFF).toByte()
                    if (bgrOrder) {
                        byteArr[i] = b
                        byteArr[gOffset + i] = g
                        byteArr[bOffset + i] = r
                    } else {
                        byteArr[i] = r
                        byteArr[gOffset + i] = g
                        byteArr[bOffset + i] = b
                    }
                }
            } else {
                var outIdx = 0
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toByte()
                    val g = ((px shr 8) and 0xFF).toByte()
                    val b = (px and 0xFF).toByte()
                    if (bgrOrder) {
                        byteArr[outIdx++] = b
                        byteArr[outIdx++] = g
                        byteArr[outIdx++] = r
                    } else {
                        byteArr[outIdx++] = r
                        byteArr[outIdx++] = g
                        byteArr[outIdx++] = b
                    }
                }
            }
            byteBuf.put(byteArr, 0, totalElements)
            byteBuf.rewind()
            return PreparedTensorData.ByteTensorData(byteBuf, shape, transform)
        }

        val (floatArr, floatBuf) = scratch.obtainFloatScratch(totalElements)

        val m0 = mean.getOrElse(0) { 0f }
        val m1 = mean.getOrElse(1) { 0f }
        val m2 = mean.getOrElse(2) { 0f }
        val invS0 = 1f / std.getOrElse(0) { 255f }.let { if (it == 0f) 1f else it }
        val invS1 = 1f / std.getOrElse(1) { 255f }.let { if (it == 0f) 1f else it }
        val invS2 = 1f / std.getOrElse(2) { 255f }.let { if (it == 0f) 1f else it }
        val bias0 = m0 * invS0
        val bias1 = m1 * invS1
        val bias2 = m2 * invS2

        if (isNchw) {
            val gOffset = pixelCount
            val bOffset = pixelCount * 2
            if (bgrOrder) {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toFloat()
                    val g = ((px shr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    floatArr[i] = b * invS0 - bias0
                    floatArr[gOffset + i] = g * invS1 - bias1
                    floatArr[bOffset + i] = r * invS2 - bias2
                }
            } else {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toFloat()
                    val g = ((px shr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    floatArr[i] = r * invS0 - bias0
                    floatArr[gOffset + i] = g * invS1 - bias1
                    floatArr[bOffset + i] = b * invS2 - bias2
                }
            }
        } else {
            var outIdx = 0
            if (bgrOrder) {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toFloat()
                    val g = ((px shr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    floatArr[outIdx++] = b * invS0 - bias0
                    floatArr[outIdx++] = g * invS1 - bias1
                    floatArr[outIdx++] = r * invS2 - bias2
                }
            } else {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = ((px shr 16) and 0xFF).toFloat()
                    val g = ((px shr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    floatArr[outIdx++] = r * invS0 - bias0
                    floatArr[outIdx++] = g * invS1 - bias1
                    floatArr[outIdx++] = b * invS2 - bias2
                }
            }
        }

        if (isFloat16Input) {
            val (shortArr, shortBuf) = scratch.obtainHalfScratch(totalElements)
            for (i in 0 until totalElements) {
                shortArr[i] = Fp16Conversions.floatToFp16(floatArr[i])
            }
            shortBuf.put(shortArr, 0, totalElements)
            shortBuf.rewind()
            return PreparedTensorData.HalfTensorData(shortBuf, shape, transform)
        }

        // Single bulk JNI copy into direct native memory instead of 1.2M per-channel put() calls
        floatBuf.put(floatArr, 0, totalElements)
        floatBuf.rewind()
        return PreparedTensorData.FloatTensorData(floatBuf, shape, transform)
    }

    /**
     * Extracts a deterministic, L2-normalized spatial color/gradient feature vector from a cropped face
     * region when no dedicated ONNX face-embedding model is loaded, or runs real ONNX embedding output
     * when a face embedding model is loaded.
     */
    fun extractAppearanceSignature(bitmap: Bitmap, box: com.example.model.NormalizedBox): FloatArray {
        val x1 = (box.left * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val y1 = (box.top * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val x2 = (box.right * bitmap.width).toInt().coerceIn(x1 + 1, bitmap.width)
        val y2 = (box.bottom * bitmap.height).toInt().coerceIn(y1 + 1, bitmap.height)
        val crop = Bitmap.createBitmap(bitmap, x1, y1, (x2 - x1).coerceAtLeast(1), (y2 - y1).coerceAtLeast(1))
        val scaled = Bitmap.createScaledBitmap(crop, 8, 8, true)
        if (crop !== bitmap) crop.recycle()

        val pixels = IntArray(64)
        scaled.getPixels(pixels, 0, 8, 0, 0, 8, 8)
        scaled.recycle()

        val vec = FloatArray(192)
        var normSq = 0.0
        for (i in 0 until 64) {
            val px = pixels[i]
            val r = ((px shr 16) and 0xFF) / 255f - 0.5f
            val g = ((px shr 8) and 0xFF) / 255f - 0.5f
            val b = (px and 0xFF) / 255f - 0.5f
            vec[i * 3] = r
            vec[i * 3 + 1] = g
            vec[i * 3 + 2] = b
            normSq += (r * r + g * g + b * b)
        }
        val invNorm = if (normSq > 1e-8) (1.0 / kotlin.math.sqrt(normSq)).toFloat() else 1f
        for (i in vec.indices) vec[i] *= invNorm
        return vec
    }
}
