package com.example.engine

import ai.onnxruntime.platform.Fp16Conversions
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import com.example.camera.RawCameraFrame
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
        val array: FloatArray,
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
        val array: ByteArray,
        val shape: LongArray,
        override val transform: LetterboxTransform,
    ) : PreparedTensorData
}

/**
 * Pure-Kotlin coordinate & LUT helper exposed internally for unit-testing rotation/mirror math
 * without requiring Android graphics framework runtime classes.
 */
internal object RawFrameMappingHelper {

    data class AxisByteOffsets(
        val xTerms: IntArray,
        val yTerms: IntArray,
        val activeX0: Int,
        val activeX1: Int,
        val activeY0: Int,
        val activeY1: Int,
        val transform: LetterboxTransform,
    )

    fun buildAxisByteOffsets(
        rawWidth: Int,
        rawHeight: Int,
        rowStride: Int,
        pixelStride: Int,
        rotationDegrees: Int,
        mirrorHorizontally: Boolean,
        targetWidth: Int,
        targetHeight: Int,
        outXTerms: IntArray? = null,
        outYTerms: IntArray? = null,
    ): AxisByteOffsets {
        val rot = ((rotationDegrees % 360) + 360) % 360
        val rotated90or270 = rot == 90 || rot == 270
        val uprightW = (if (rotated90or270) rawHeight else rawWidth).coerceAtLeast(1)
        val uprightH = (if (rotated90or270) rawWidth else rawHeight).coerceAtLeast(1)

        val scale = min(targetWidth.toFloat() / uprightW, targetHeight.toFloat() / uprightH)
        val scaledW = uprightW * scale
        val scaledH = uprightH * scale
        val padX = (targetWidth - scaledW) * 0.5f
        val padY = (targetHeight - scaledH) * 0.5f

        val activeX0 = padX.toInt().coerceIn(0, targetWidth)
        val activeX1 = (padX + scaledW).toInt().coerceIn(activeX0, targetWidth)
        val activeY0 = padY.toInt().coerceIn(0, targetHeight)
        val activeY1 = (padY + scaledH).toInt().coerceIn(activeY0, targetHeight)

        val xTerms = if (outXTerms != null && outXTerms.size >= targetWidth) outXTerms else IntArray(targetWidth)
        val yTerms = if (outYTerms != null && outYTerms.size >= targetHeight) outYTerms else IntArray(targetHeight)

        val invScale = if (scale > 0f) 1f / scale else 1f
        val maxUx = uprightW - 1
        val maxUy = uprightH - 1
        val maxRawX = (rawWidth - 1).coerceAtLeast(0)
        val maxRawY = (rawHeight - 1).coerceAtLeast(0)

        for (tx in activeX0 until activeX1) {
            val ux = (((tx + 0.5f) - padX) * invScale).toInt().coerceIn(0, maxUx)
            val mx = if (mirrorHorizontally) (maxUx - ux) else ux
            xTerms[tx] = when (rot) {
                90 -> (maxRawY - mx).coerceIn(0, maxRawY) * rowStride
                180 -> (maxRawX - mx).coerceIn(0, maxRawX) * pixelStride
                270 -> mx.coerceIn(0, maxRawY) * rowStride
                else -> mx.coerceIn(0, maxRawX) * pixelStride
            }
        }

        for (ty in activeY0 until activeY1) {
            val my = (((ty + 0.5f) - padY) * invScale).toInt().coerceIn(0, maxUy)
            yTerms[ty] = when (rot) {
                90 -> my.coerceIn(0, maxRawX) * pixelStride
                180 -> (maxRawY - my).coerceIn(0, maxRawY) * rowStride
                270 -> (maxRawX - my).coerceIn(0, maxRawX) * pixelStride
                else -> my.coerceIn(0, maxRawY) * rowStride
            }
        }

        return AxisByteOffsets(
            xTerms = xTerms,
            yTerms = yTerms,
            activeX0 = activeX0,
            activeX1 = activeX1,
            activeY0 = activeY0,
            activeY1 = activeY1,
            transform = LetterboxTransform(
                sourceWidth = uprightW,
                sourceHeight = uprightH,
                targetWidth = targetWidth,
                targetHeight = targetHeight,
                scale = scale,
                padX = padX,
                padY = padY,
            ),
        )
    }
}

object TensorPreprocessor {

    private val letterboxBgColor = Color.rgb(114, 114, 114)
    private const val LETTERBOX_GRAY_BYTE: Byte = 114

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

        // Cached LUTs (256-entry normalization tables avoid inner-loop float division)
        var lutKey: Long = 0L
        val lut0 = FloatArray(256)
        val lut1 = FloatArray(256)
        val lut2 = FloatArray(256)
        val lut0Fp16 = ShortArray(256)
        val lut1Fp16 = ShortArray(256)
        val lut2Fp16 = ShortArray(256)
        var quantLutKey: Long = 0L
        val lut0Byte = ByteArray(256)
        val lut1Byte = ByteArray(256)
        val lut2Byte = ByteArray(256)

        // Cached raw-camera-to-tensor axis mapping (recomputed only on resolution/rotation change)
        var geomKey: Long = 0L
        var xTerms = IntArray(0)
        var yTerms = IntArray(0)
        var cachedMapping: RawFrameMappingHelper.AxisByteOffsets? = null

        // Tracks whether letterbox pad area is already prefilled with gray(114)
        var padFillKey: Long = 0L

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
            if (floatArray.size != elementCount) {
                floatArray = FloatArray(elementCount)
                padFillKey = 0L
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
            if (shortArray.size != elementCount) {
                shortArray = ShortArray(elementCount)
                padFillKey = 0L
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
            if (byteArray.size != byteCount) {
                byteArray = ByteArray(byteCount)
                padFillKey = 0L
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

        fun ensureNormalizationLuts(
            mean: FloatArray,
            std: FloatArray,
            includeFp16: Boolean,
        ) {
            val m0 = mean.getOrElse(0) { 0f }
            val m1 = mean.getOrElse(1) { 0f }
            val m2 = mean.getOrElse(2) { 0f }
            val s0 = std.getOrElse(0) { 255f }.let { if (it == 0f) 1f else it }
            val s1 = std.getOrElse(1) { 255f }.let { if (it == 0f) 1f else it }
            val s2 = std.getOrElse(2) { 255f }.let { if (it == 0f) 1f else it }

            var key = m0.toBits().toLong()
            key = key * 31L + m1.toBits().toLong()
            key = key * 31L + m2.toBits().toLong()
            key = key * 31L + s0.toBits().toLong()
            key = key * 31L + s1.toBits().toLong()
            key = key * 31L + s2.toBits().toLong()
            key = key * 31L + (if (includeFp16) 1L else 0L)

            if (key == lutKey) return

            val invS0 = 1f / s0
            val invS1 = 1f / s1
            val invS2 = 1f / s2
            val bias0 = m0 * invS0
            val bias1 = m1 * invS1
            val bias2 = m2 * invS2

            for (v in 0 until 256) {
                val fv = v.toFloat()
                val f0 = fv * invS0 - bias0
                val f1 = fv * invS1 - bias1
                val f2 = fv * invS2 - bias2
                lut0[v] = f0
                lut1[v] = f1
                lut2[v] = f2
                if (includeFp16) {
                    lut0Fp16[v] = Fp16Conversions.floatToFp16(f0)
                    lut1Fp16[v] = Fp16Conversions.floatToFp16(f1)
                    lut2Fp16[v] = Fp16Conversions.floatToFp16(f2)
                }
            }
            lutKey = key
            padFillKey = 0L
        }

        fun ensureQuantizedByteLuts(
            mean: FloatArray,
            std: FloatArray,
            isSignedInt8: Boolean,
            quantScale: Float,
            quantZeroPoint: Int,
        ) {
            val m0 = mean.getOrElse(0) { 0f }
            val m1 = mean.getOrElse(1) { 0f }
            val m2 = mean.getOrElse(2) { 0f }
            val s0 = std.getOrElse(0) { 255f }.let { if (it == 0f) 1f else it }
            val s1 = std.getOrElse(1) { 255f }.let { if (it == 0f) 1f else it }
            val s2 = std.getOrElse(2) { 255f }.let { if (it == 0f) 1f else it }
            val safeQScale = if (quantScale == 0f) 1f else quantScale

            var key = m0.toBits().toLong()
            key = key * 31L + m1.toBits().toLong()
            key = key * 31L + m2.toBits().toLong()
            key = key * 31L + s0.toBits().toLong()
            key = key * 31L + s1.toBits().toLong()
            key = key * 31L + s2.toBits().toLong()
            key = key * 31L + safeQScale.toBits().toLong()
            key = key * 31L + quantZeroPoint.toLong()
            key = key * 31L + (if (isSignedInt8) 1L else 0L)
            if (key == quantLutKey) return

            val invS0 = 1f / s0
            val invS1 = 1f / s1
            val invS2 = 1f / s2
            val bias0 = m0 * invS0
            val bias1 = m1 * invS1
            val bias2 = m2 * invS2
            val invQScale = 1f / safeQScale
            val minQ = if (isSignedInt8) -128 else 0
            val maxQ = if (isSignedInt8) 127 else 255

            for (v in 0 until 256) {
                val fv = v.toFloat()
                val f0 = fv * invS0 - bias0
                val f1 = fv * invS1 - bias1
                val f2 = fv * invS2 - bias2
                lut0Byte[v] = kotlin.math.round(f0 * invQScale + quantZeroPoint).toInt().coerceIn(minQ, maxQ).toByte()
                lut1Byte[v] = kotlin.math.round(f1 * invQScale + quantZeroPoint).toInt().coerceIn(minQ, maxQ).toByte()
                lut2Byte[v] = kotlin.math.round(f2 * invQScale + quantZeroPoint).toInt().coerceIn(minQ, maxQ).toByte()
            }
            quantLutKey = key
            padFillKey = 0L
        }

        fun obtainGeometryMapping(
            frame: RawCameraFrame,
            targetWidth: Int,
            targetHeight: Int,
        ): RawFrameMappingHelper.AxisByteOffsets {
            var key = frame.width.toLong()
            key = key * 31L + frame.height
            key = key * 31L + frame.rowStride
            key = key * 31L + frame.pixelStride
            key = key * 31L + frame.rotationDegrees
            key = key * 31L + (if (frame.mirrorHorizontally) 1L else 0L)
            key = key * 31L + targetWidth
            key = key * 31L + targetHeight

            val existing = cachedMapping
            if (existing != null && key == geomKey) {
                return existing
            }

            if (xTerms.size < targetWidth) xTerms = IntArray(targetWidth)
            if (yTerms.size < targetHeight) yTerms = IntArray(targetHeight)

            val built = RawFrameMappingHelper.buildAxisByteOffsets(
                rawWidth = frame.width,
                rawHeight = frame.height,
                rowStride = frame.rowStride,
                pixelStride = frame.pixelStride,
                rotationDegrees = frame.rotationDegrees,
                mirrorHorizontally = frame.mirrorHorizontally,
                targetWidth = targetWidth,
                targetHeight = targetHeight,
                outXTerms = xTerms,
                outYTerms = yTerms,
            )
            cachedMapping = built
            geomKey = key
            padFillKey = 0L
            return built
        }
    }

    // Static fallback scratch (used on Photo Picker static images)
    private val threadScratch = object : ThreadLocal<PreprocessScratch>() {
        override fun initialValue(): PreprocessScratch = PreprocessScratch()
    }

    // Triple-buffered native tensor scratch slots so Stage 1 (Preprocess) and Stage 2 (ORT inference)
    // never share or overwrite a native DirectBuffer while the other stage is active.
    private val liveSlots = Array(3) { PreprocessScratch() }

    /**
     * Ultra-fast zero-Bitmap path for live CameraX frames:
     * Combines rotation, front-camera mirror, letterbox scaling, RGB/BGR channel reorder,
     * affine LUT normalization, and NCHW/NHWC layout packing into a single fused pass directly
     * from [RawCameraFrame.bytes] into a pooled native [DirectBuffer].
     */
    fun prepareFromRawFrame(
        frame: RawCameraFrame,
        slotIndex: Int,
        targetWidth: Int,
        targetHeight: Int,
        isNchw: Boolean,
        isFloatInput: Boolean,
        isFloat16Input: Boolean = false,
        isSignedInt8Input: Boolean = false,
        quantScale: Float = 1f,
        quantZeroPoint: Int = 0,
        bgrOrder: Boolean,
        mean: FloatArray,
        std: FloatArray,
    ): PreparedTensorData {
        val scratch = liveSlots[slotIndex.coerceIn(0, liveSlots.lastIndex)]
        val mapping = scratch.obtainGeometryMapping(frame, targetWidth, targetHeight)
        val xTerms = mapping.xTerms
        val yTerms = mapping.yTerms
        val ax0 = mapping.activeX0
        val ax1 = mapping.activeX1
        val ay0 = mapping.activeY0
        val ay1 = mapping.activeY1
        val srcBytes = frame.bytes
        val maxValidOffset = frame.validLength - 3

        val pixelCount = targetWidth * targetHeight
        val totalElements = pixelCount * 3
        val shape = if (isNchw) {
            longArrayOf(1L, 3L, targetHeight.toLong(), targetWidth.toLong())
        } else {
            longArrayOf(1L, targetHeight.toLong(), targetWidth.toLong(), 3L)
        }

        val useQuantByteLut = !isFloatInput && !isFloat16Input &&
            (isSignedInt8Input || quantScale != 1f || quantZeroPoint != 0)
        if (isFloatInput || isFloat16Input) {
            scratch.ensureNormalizationLuts(mean, std, includeFp16 = isFloat16Input)
        } else if (useQuantByteLut) {
            scratch.ensureQuantizedByteLuts(mean, std, isSignedInt8Input, quantScale, quantZeroPoint)
        }

        val modeTag = (if (isNchw) 1L else 0L) or
            (if (bgrOrder) 2L else 0L) or
            (if (isFloat16Input) 4L else if (isFloatInput) 8L else 16L)
        val activeLutKey = if (useQuantByteLut) scratch.quantLutKey else scratch.lutKey
        val desiredPadKey = scratch.geomKey * 31L + activeLutKey * 7L + modeTag

        if (!isFloatInput && !isFloat16Input) {
            val (byteArr, byteBuf) = scratch.obtainByteScratch(totalElements)
            val bl0 = scratch.lut0Byte
            val bl1 = scratch.lut1Byte
            val bl2 = scratch.lut2Byte
            if (scratch.padFillKey != desiredPadKey) {
                if (useQuantByteLut) {
                    val p0 = bl0[114]
                    val p1 = bl1[114]
                    val p2 = bl2[114]
                    if (isNchw) {
                        java.util.Arrays.fill(byteArr, 0, pixelCount, p0)
                        java.util.Arrays.fill(byteArr, pixelCount, pixelCount * 2, p1)
                        java.util.Arrays.fill(byteArr, pixelCount * 2, totalElements, p2)
                    } else {
                        var i = 0
                        while (i < totalElements) {
                            byteArr[i++] = p0
                            byteArr[i++] = p1
                            byteArr[i++] = p2
                        }
                    }
                } else {
                    java.util.Arrays.fill(byteArr, 0, totalElements, LETTERBOX_GRAY_BYTE)
                }
                scratch.padFillKey = desiredPadKey
            }
            if (isNchw) {
                val gBase = pixelCount
                val bBase = pixelCount * 2
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    val rowStart = ty * targetWidth + ax0
                    var out0 = rowStart
                    var out1 = gBase + rowStart
                    var out2 = bBase + rowStart
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            if (useQuantByteLut) {
                                if (bgrOrder) {
                                    byteArr[out0] = bl0[srcBytes[off + 2].toInt() and 0xFF]
                                    byteArr[out1] = bl1[srcBytes[off + 1].toInt() and 0xFF]
                                    byteArr[out2] = bl2[srcBytes[off].toInt() and 0xFF]
                                } else {
                                    byteArr[out0] = bl0[srcBytes[off].toInt() and 0xFF]
                                    byteArr[out1] = bl1[srcBytes[off + 1].toInt() and 0xFF]
                                    byteArr[out2] = bl2[srcBytes[off + 2].toInt() and 0xFF]
                                }
                            } else if (bgrOrder) {
                                byteArr[out0] = srcBytes[off + 2]
                                byteArr[out1] = srcBytes[off + 1]
                                byteArr[out2] = srcBytes[off]
                            } else {
                                byteArr[out0] = srcBytes[off]
                                byteArr[out1] = srcBytes[off + 1]
                                byteArr[out2] = srcBytes[off + 2]
                            }
                        }
                        out0++
                        out1++
                        out2++
                    }
                }
            } else {
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    var outIdx = (ty * targetWidth + ax0) * 3
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            if (useQuantByteLut) {
                                if (bgrOrder) {
                                    byteArr[outIdx] = bl0[srcBytes[off + 2].toInt() and 0xFF]
                                    byteArr[outIdx + 1] = bl1[srcBytes[off + 1].toInt() and 0xFF]
                                    byteArr[outIdx + 2] = bl2[srcBytes[off].toInt() and 0xFF]
                                } else {
                                    byteArr[outIdx] = bl0[srcBytes[off].toInt() and 0xFF]
                                    byteArr[outIdx + 1] = bl1[srcBytes[off + 1].toInt() and 0xFF]
                                    byteArr[outIdx + 2] = bl2[srcBytes[off + 2].toInt() and 0xFF]
                                }
                            } else if (bgrOrder) {
                                byteArr[outIdx] = srcBytes[off + 2]
                                byteArr[outIdx + 1] = srcBytes[off + 1]
                                byteArr[outIdx + 2] = srcBytes[off]
                            } else {
                                byteArr[outIdx] = srcBytes[off]
                                byteArr[outIdx + 1] = srcBytes[off + 1]
                                byteArr[outIdx + 2] = srcBytes[off + 2]
                            }
                        }
                        outIdx += 3
                    }
                }
            }
            byteBuf.put(byteArr, 0, totalElements)
            byteBuf.rewind()
            return PreparedTensorData.ByteTensorData(byteBuf, byteArr, shape, mapping.transform)
        }

        val lut0 = scratch.lut0
        val lut1 = scratch.lut1
        val lut2 = scratch.lut2

        if (isFloat16Input) {
            val (shortArr, shortBuf) = scratch.obtainHalfScratch(totalElements)
            val hl0 = scratch.lut0Fp16
            val hl1 = scratch.lut1Fp16
            val hl2 = scratch.lut2Fp16
            if (scratch.padFillKey != desiredPadKey) {
                val p0 = hl0[114]
                val p1 = hl1[114]
                val p2 = hl2[114]
                if (isNchw) {
                    java.util.Arrays.fill(shortArr, 0, pixelCount, p0)
                    java.util.Arrays.fill(shortArr, pixelCount, pixelCount * 2, p1)
                    java.util.Arrays.fill(shortArr, pixelCount * 2, totalElements, p2)
                } else {
                    var i = 0
                    while (i < totalElements) {
                        shortArr[i++] = p0
                        shortArr[i++] = p1
                        shortArr[i++] = p2
                    }
                }
                scratch.padFillKey = desiredPadKey
            }

            if (isNchw) {
                val c1Base = pixelCount
                val c2Base = pixelCount * 2
                if (bgrOrder) {
                    for (ty in ay0 until ay1) {
                        val yOff = yTerms[ty]
                        val rowStart = ty * targetWidth + ax0
                        var out0 = rowStart
                        var out1 = c1Base + rowStart
                        var out2 = c2Base + rowStart
                        for (tx in ax0 until ax1) {
                            val off = yOff + xTerms[tx]
                            if (off in 0 until maxValidOffset) {
                                shortArr[out0] = hl0[srcBytes[off + 2].toInt() and 0xFF]
                                shortArr[out1] = hl1[srcBytes[off + 1].toInt() and 0xFF]
                                shortArr[out2] = hl2[srcBytes[off].toInt() and 0xFF]
                            }
                            out0++
                            out1++
                            out2++
                        }
                    }
                } else {
                    for (ty in ay0 until ay1) {
                        val yOff = yTerms[ty]
                        val rowStart = ty * targetWidth + ax0
                        var out0 = rowStart
                        var out1 = c1Base + rowStart
                        var out2 = c2Base + rowStart
                        for (tx in ax0 until ax1) {
                            val off = yOff + xTerms[tx]
                            if (off in 0 until maxValidOffset) {
                                shortArr[out0] = hl0[srcBytes[off].toInt() and 0xFF]
                                shortArr[out1] = hl1[srcBytes[off + 1].toInt() and 0xFF]
                                shortArr[out2] = hl2[srcBytes[off + 2].toInt() and 0xFF]
                            }
                            out0++
                            out1++
                            out2++
                        }
                    }
                }
            } else {
                if (bgrOrder) {
                    for (ty in ay0 until ay1) {
                        val yOff = yTerms[ty]
                        var outIdx = (ty * targetWidth + ax0) * 3
                        for (tx in ax0 until ax1) {
                            val off = yOff + xTerms[tx]
                            if (off in 0 until maxValidOffset) {
                                shortArr[outIdx] = hl0[srcBytes[off + 2].toInt() and 0xFF]
                                shortArr[outIdx + 1] = hl1[srcBytes[off + 1].toInt() and 0xFF]
                                shortArr[outIdx + 2] = hl2[srcBytes[off].toInt() and 0xFF]
                            }
                            outIdx += 3
                        }
                    }
                } else {
                    for (ty in ay0 until ay1) {
                        val yOff = yTerms[ty]
                        var outIdx = (ty * targetWidth + ax0) * 3
                        for (tx in ax0 until ax1) {
                            val off = yOff + xTerms[tx]
                            if (off in 0 until maxValidOffset) {
                                shortArr[outIdx] = hl0[srcBytes[off].toInt() and 0xFF]
                                shortArr[outIdx + 1] = hl1[srcBytes[off + 1].toInt() and 0xFF]
                                shortArr[outIdx + 2] = hl2[srcBytes[off + 2].toInt() and 0xFF]
                            }
                            outIdx += 3
                        }
                    }
                }
            }

            shortBuf.put(shortArr, 0, totalElements)
            shortBuf.rewind()
            return PreparedTensorData.HalfTensorData(shortBuf, shape, mapping.transform)
        }

        val (floatArr, floatBuf) = scratch.obtainFloatScratch(totalElements)
        if (scratch.padFillKey != desiredPadKey) {
            val p0 = lut0[114]
            val p1 = lut1[114]
            val p2 = lut2[114]
            if (isNchw) {
                java.util.Arrays.fill(floatArr, 0, pixelCount, p0)
                java.util.Arrays.fill(floatArr, pixelCount, pixelCount * 2, p1)
                java.util.Arrays.fill(floatArr, pixelCount * 2, totalElements, p2)
            } else {
                var i = 0
                while (i < totalElements) {
                    floatArr[i++] = p0
                    floatArr[i++] = p1
                    floatArr[i++] = p2
                }
            }
            scratch.padFillKey = desiredPadKey
        }

        if (isNchw) {
            val c1Base = pixelCount
            val c2Base = pixelCount * 2
            if (bgrOrder) {
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    val rowStart = ty * targetWidth + ax0
                    var out0 = rowStart
                    var out1 = c1Base + rowStart
                    var out2 = c2Base + rowStart
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            floatArr[out0] = lut0[srcBytes[off + 2].toInt() and 0xFF]
                            floatArr[out1] = lut1[srcBytes[off + 1].toInt() and 0xFF]
                            floatArr[out2] = lut2[srcBytes[off].toInt() and 0xFF]
                        }
                        out0++
                        out1++
                        out2++
                    }
                }
            } else {
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    val rowStart = ty * targetWidth + ax0
                    var out0 = rowStart
                    var out1 = c1Base + rowStart
                    var out2 = c2Base + rowStart
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            floatArr[out0] = lut0[srcBytes[off].toInt() and 0xFF]
                            floatArr[out1] = lut1[srcBytes[off + 1].toInt() and 0xFF]
                            floatArr[out2] = lut2[srcBytes[off + 2].toInt() and 0xFF]
                        }
                        out0++
                        out1++
                        out2++
                    }
                }
            }
        } else {
            if (bgrOrder) {
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    var outIdx = (ty * targetWidth + ax0) * 3
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            floatArr[outIdx] = lut0[srcBytes[off + 2].toInt() and 0xFF]
                            floatArr[outIdx + 1] = lut1[srcBytes[off + 1].toInt() and 0xFF]
                            floatArr[outIdx + 2] = lut2[srcBytes[off].toInt() and 0xFF]
                        }
                        outIdx += 3
                    }
                }
            } else {
                for (ty in ay0 until ay1) {
                    val yOff = yTerms[ty]
                    var outIdx = (ty * targetWidth + ax0) * 3
                    for (tx in ax0 until ax1) {
                        val off = yOff + xTerms[tx]
                        if (off in 0 until maxValidOffset) {
                            floatArr[outIdx] = lut0[srcBytes[off].toInt() and 0xFF]
                            floatArr[outIdx + 1] = lut1[srcBytes[off + 1].toInt() and 0xFF]
                            floatArr[outIdx + 2] = lut2[srcBytes[off + 2].toInt() and 0xFF]
                        }
                        outIdx += 3
                    }
                }
            }
        }

        floatBuf.put(floatArr, 0, totalElements)
        floatBuf.rewind()
        return PreparedTensorData.FloatTensorData(floatBuf, floatArr, shape, mapping.transform)
    }

    fun prepare(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        isNchw: Boolean,
        isFloatInput: Boolean,
        isFloat16Input: Boolean = false,
        isSignedInt8Input: Boolean = false,
        quantScale: Float = 1f,
        quantZeroPoint: Int = 0,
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
            val useQuantByteLut = isSignedInt8Input || quantScale != 1f || quantZeroPoint != 0
            if (useQuantByteLut) {
                scratch.ensureQuantizedByteLuts(mean, std, isSignedInt8Input, quantScale, quantZeroPoint)
            }
            val bl0 = scratch.lut0Byte
            val bl1 = scratch.lut1Byte
            val bl2 = scratch.lut2Byte
            if (isNchw) {
                val gOffset = pixelCount
                val bOffset = pixelCount * 2
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    if (useQuantByteLut) {
                        if (bgrOrder) {
                            byteArr[i] = bl0[b]
                            byteArr[gOffset + i] = bl1[g]
                            byteArr[bOffset + i] = bl2[r]
                        } else {
                            byteArr[i] = bl0[r]
                            byteArr[gOffset + i] = bl1[g]
                            byteArr[bOffset + i] = bl2[b]
                        }
                    } else if (bgrOrder) {
                        byteArr[i] = b.toByte()
                        byteArr[gOffset + i] = g.toByte()
                        byteArr[bOffset + i] = r.toByte()
                    } else {
                        byteArr[i] = r.toByte()
                        byteArr[gOffset + i] = g.toByte()
                        byteArr[bOffset + i] = b.toByte()
                    }
                }
            } else {
                var outIdx = 0
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    if (useQuantByteLut) {
                        if (bgrOrder) {
                            byteArr[outIdx++] = bl0[b]
                            byteArr[outIdx++] = bl1[g]
                            byteArr[outIdx++] = bl2[r]
                        } else {
                            byteArr[outIdx++] = bl0[r]
                            byteArr[outIdx++] = bl1[g]
                            byteArr[outIdx++] = bl2[b]
                        }
                    } else if (bgrOrder) {
                        byteArr[outIdx++] = b.toByte()
                        byteArr[outIdx++] = g.toByte()
                        byteArr[outIdx++] = r.toByte()
                    } else {
                        byteArr[outIdx++] = r.toByte()
                        byteArr[outIdx++] = g.toByte()
                        byteArr[outIdx++] = b.toByte()
                    }
                }
            }
            byteBuf.put(byteArr, 0, totalElements)
            byteBuf.rewind()
            return PreparedTensorData.ByteTensorData(byteBuf, byteArr, shape, transform)
        }

        scratch.ensureNormalizationLuts(mean, std, includeFp16 = isFloat16Input)
        val lut0 = scratch.lut0
        val lut1 = scratch.lut1
        val lut2 = scratch.lut2

        if (isFloat16Input) {
            val (shortArr, shortBuf) = scratch.obtainHalfScratch(totalElements)
            val hl0 = scratch.lut0Fp16
            val hl1 = scratch.lut1Fp16
            val hl2 = scratch.lut2Fp16
            if (isNchw) {
                val gOffset = pixelCount
                val bOffset = pixelCount * 2
                if (bgrOrder) {
                    for (i in 0 until pixelCount) {
                        val px = pixels[i]
                        shortArr[i] = hl0[px and 0xFF]
                        shortArr[gOffset + i] = hl1[(px shr 8) and 0xFF]
                        shortArr[bOffset + i] = hl2[(px shr 16) and 0xFF]
                    }
                } else {
                    for (i in 0 until pixelCount) {
                        val px = pixels[i]
                        shortArr[i] = hl0[(px shr 16) and 0xFF]
                        shortArr[gOffset + i] = hl1[(px shr 8) and 0xFF]
                        shortArr[bOffset + i] = hl2[px and 0xFF]
                    }
                }
            } else {
                var outIdx = 0
                if (bgrOrder) {
                    for (i in 0 until pixelCount) {
                        val px = pixels[i]
                        shortArr[outIdx++] = hl0[px and 0xFF]
                        shortArr[outIdx++] = hl1[(px shr 8) and 0xFF]
                        shortArr[outIdx++] = hl2[(px shr 16) and 0xFF]
                    }
                } else {
                    for (i in 0 until pixelCount) {
                        val px = pixels[i]
                        shortArr[outIdx++] = hl0[(px shr 16) and 0xFF]
                        shortArr[outIdx++] = hl1[(px shr 8) and 0xFF]
                        shortArr[outIdx++] = hl2[px and 0xFF]
                    }
                }
            }
            shortBuf.put(shortArr, 0, totalElements)
            shortBuf.rewind()
            return PreparedTensorData.HalfTensorData(shortBuf, shape, transform)
        }

        val (floatArr, floatBuf) = scratch.obtainFloatScratch(totalElements)
        if (isNchw) {
            val gOffset = pixelCount
            val bOffset = pixelCount * 2
            if (bgrOrder) {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    floatArr[i] = lut0[px and 0xFF]
                    floatArr[gOffset + i] = lut1[(px shr 8) and 0xFF]
                    floatArr[bOffset + i] = lut2[(px shr 16) and 0xFF]
                }
            } else {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    floatArr[i] = lut0[(px shr 16) and 0xFF]
                    floatArr[gOffset + i] = lut1[(px shr 8) and 0xFF]
                    floatArr[bOffset + i] = lut2[px and 0xFF]
                }
            }
        } else {
            var outIdx = 0
            if (bgrOrder) {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    floatArr[outIdx++] = lut0[px and 0xFF]
                    floatArr[outIdx++] = lut1[(px shr 8) and 0xFF]
                    floatArr[outIdx++] = lut2[(px shr 16) and 0xFF]
                }
            } else {
                for (i in 0 until pixelCount) {
                    val px = pixels[i]
                    floatArr[outIdx++] = lut0[(px shr 16) and 0xFF]
                    floatArr[outIdx++] = lut1[(px shr 8) and 0xFF]
                    floatArr[outIdx++] = lut2[px and 0xFF]
                }
            }
        }

        // Single bulk JNI copy into direct native memory instead of 1.2M per-channel put() calls
        floatBuf.put(floatArr, 0, totalElements)
        floatBuf.rewind()
        return PreparedTensorData.FloatTensorData(floatBuf, floatArr, shape, transform)
    }

    /**
     * Extracts a deterministic, L2-normalized spatial color/gradient feature vector from a cropped face
     * region when no dedicated ONNX face-embedding model is loaded.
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
