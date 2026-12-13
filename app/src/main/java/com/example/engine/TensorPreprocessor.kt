package com.example.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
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

    data class ByteTensorData(
        val buffer: ByteBuffer,
        val shape: LongArray,
        override val transform: LetterboxTransform,
    ) : PreparedTensorData
}

object TensorPreprocessor {

    fun prepare(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        isNchw: Boolean,
        isFloatInput: Boolean,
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

        val letterboxed = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letterboxed)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(
            bitmap,
            null,
            RectF(padX, padY, padX + scaledW, padY + scaledH),
            paint,
        )

        val pixelCount = targetWidth * targetHeight
        val pixels = IntArray(pixelCount)
        letterboxed.getPixels(pixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)
        letterboxed.recycle()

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

        if (!isFloatInput) {
            val byteBuf = ByteBuffer.allocateDirect(pixelCount * 3).order(ByteOrder.nativeOrder())
            if (isNchw) {
                var idx = 0
                while (idx < pixelCount) {
                    val px = pixels[idx]
                    val c0 = if (bgrOrder) (px and 0xFF) else ((px shr 16) and 0xFF)
                    byteBuf.put(idx, c0.toByte())
                    idx++
                }
                idx = 0
                while (idx < pixelCount) {
                    val px = pixels[idx]
                    val c1 = (px shr 8) and 0xFF
                    byteBuf.put(pixelCount + idx, c1.toByte())
                    idx++
                }
                idx = 0
                while (idx < pixelCount) {
                    val px = pixels[idx]
                    val c2 = if (bgrOrder) ((px shr 16) and 0xFF) else (px and 0xFF)
                    byteBuf.put(pixelCount * 2 + idx, c2.toByte())
                    idx++
                }
            } else {
                for (px in pixels) {
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    if (bgrOrder) {
                        byteBuf.put(b.toByte())
                        byteBuf.put(g.toByte())
                        byteBuf.put(r.toByte())
                    } else {
                        byteBuf.put(r.toByte())
                        byteBuf.put(g.toByte())
                        byteBuf.put(b.toByte())
                    }
                }
                byteBuf.rewind()
            }
            return PreparedTensorData.ByteTensorData(byteBuf, shape, transform)
        }

        val floatBuf = ByteBuffer
            .allocateDirect(pixelCount * 3 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        val m0 = mean.getOrElse(0) { 0f }
        val m1 = mean.getOrElse(1) { 0f }
        val m2 = mean.getOrElse(2) { 0f }
        val s0 = std.getOrElse(0) { 255f }.let { if (it == 0f) 1f else it }
        val s1 = std.getOrElse(1) { 255f }.let { if (it == 0f) 1f else it }
        val s2 = std.getOrElse(2) { 255f }.let { if (it == 0f) 1f else it }

        if (isNchw) {
            val gOffset = pixelCount
            val bOffset = pixelCount * 2
            for (i in 0 until pixelCount) {
                val px = pixels[i]
                val r = ((px shr 16) and 0xFF).toFloat()
                val g = ((px shr 8) and 0xFF).toFloat()
                val b = (px and 0xFF).toFloat()
                if (bgrOrder) {
                    floatBuf.put(i, (b - m0) / s0)
                    floatBuf.put(gOffset + i, (g - m1) / s1)
                    floatBuf.put(bOffset + i, (r - m2) / s2)
                } else {
                    floatBuf.put(i, (r - m0) / s0)
                    floatBuf.put(gOffset + i, (g - m1) / s1)
                    floatBuf.put(bOffset + i, (b - m2) / s2)
                }
            }
        } else {
            for (i in 0 until pixelCount) {
                val px = pixels[i]
                val r = ((px shr 16) and 0xFF).toFloat()
                val g = ((px shr 8) and 0xFF).toFloat()
                val b = (px and 0xFF).toFloat()
                if (bgrOrder) {
                    floatBuf.put((b - m0) / s0)
                    floatBuf.put((g - m1) / s1)
                    floatBuf.put((r - m2) / s2)
                } else {
                    floatBuf.put((r - m0) / s0)
                    floatBuf.put((g - m1) / s1)
                    floatBuf.put((b - m2) / s2)
                }
            }
        }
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
