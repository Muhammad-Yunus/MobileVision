package com.example.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer

/**
 * Reusable raw camera frame packet so CameraX ImageAnalysis never allocates Bitmaps on live frames.
 */
class RawCameraFrame(
    var bytes: ByteArray = ByteArray(0),
    var validLength: Int = 0,
    var width: Int = 0,
    var height: Int = 0,
    var rowStride: Int = 0,
    var pixelStride: Int = 4,
    var rotationDegrees: Int = 0,
    var mirrorHorizontally: Boolean = false,
    var uprightWidth: Int = 0,
    var uprightHeight: Int = 0,
    var sequence: Long = 0L,
)

object CameraFrameProcessor {

    private class FrameScratch {
        var tightBytes: ByteArray = ByteArray(0)
        var rowScratch: ByteArray = ByteArray(0)
        val matrix = Matrix()

        fun obtainTightBytes(size: Int): ByteArray {
            if (tightBytes.size < size) {
                tightBytes = ByteArray(size)
            }
            return tightBytes
        }

        fun obtainRowScratch(size: Int): ByteArray {
            if (rowScratch.size < size) {
                rowScratch = ByteArray(size)
            }
            return rowScratch
        }
    }

    private val frameScratch = object : ThreadLocal<FrameScratch>() {
        override fun initialValue(): FrameScratch = FrameScratch()
    }

    /**
     * Copies a CameraX RGBA_8888 [ImageProxy] into a pre-allocated [RawCameraFrame] in a single
     * bulk buffer read (< 1ms) with zero Bitmap allocation.
     */
    fun copyImageProxyToRawFrame(
        imageProxy: ImageProxy,
        mirrorHorizontally: Boolean,
        target: RawCameraFrame,
        sequence: Long,
    ): Boolean {
        val plane = imageProxy.planes.firstOrNull() ?: return false
        val buffer = plane.buffer
        buffer.rewind()

        val remaining = buffer.remaining()
        if (remaining <= 0) return false

        if (target.bytes.size < remaining) {
            target.bytes = ByteArray(remaining)
        }
        buffer.get(target.bytes, 0, remaining)

        val width = imageProxy.width
        val height = imageProxy.height
        val rotation = imageProxy.imageInfo.rotationDegrees
        val rotated90or270 = rotation == 90 || rotation == 270

        target.validLength = remaining
        target.width = width
        target.height = height
        target.rowStride = plane.rowStride
        target.pixelStride = plane.pixelStride.coerceAtLeast(4)
        target.rotationDegrees = rotation
        target.mirrorHorizontally = mirrorHorizontally
        target.uprightWidth = if (rotated90or270) height else width
        target.uprightHeight = if (rotated90or270) width else height
        target.sequence = sequence
        return true
    }

    /**
     * Materializes an upright [Bitmap] from a [RawCameraFrame] ONLY on demand (e.g., face enrollment
     * or low-frequency Analytics thumbnail), keeping live inference 100% Bitmap-free.
     */
    fun rawFrameToUprightBitmap(frame: RawCameraFrame): Bitmap? {
        if (frame.validLength <= 0 || frame.width <= 0 || frame.height <= 0) return null
        val width = frame.width
        val height = frame.height
        val rowStride = frame.rowStride
        val pixelStride = frame.pixelStride
        val rowPadding = rowStride - pixelStride * width

        val rawBitmap = if (rowPadding == 0 && pixelStride == 4 && frame.validLength >= width * height * 4) {
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                it.copyPixelsFromBuffer(ByteBuffer.wrap(frame.bytes, 0, width * height * 4))
            }
        } else {
            val tightLen = width * height * 4
            val tightBytes = ByteArray(tightLen)
            var dstOffset = 0
            for (y in 0 until height) {
                val srcOffset = y * rowStride
                if (srcOffset >= frame.validLength) break
                val available = frame.validLength - srcOffset
                if (pixelStride == 4) {
                    val copyLen = minOf(width * 4, available)
                    System.arraycopy(frame.bytes, srcOffset, tightBytes, dstOffset, copyLen)
                    dstOffset += width * 4
                } else {
                    for (x in 0 until width) {
                        val pIdx = srcOffset + x * pixelStride
                        if (pIdx + 3 < frame.validLength) {
                            tightBytes[dstOffset++] = frame.bytes[pIdx]
                            tightBytes[dstOffset++] = frame.bytes[pIdx + 1]
                            tightBytes[dstOffset++] = frame.bytes[pIdx + 2]
                            tightBytes[dstOffset++] = frame.bytes[pIdx + 3]
                        } else {
                            dstOffset += 4
                        }
                    }
                }
            }
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                it.copyPixelsFromBuffer(ByteBuffer.wrap(tightBytes))
            }
        }

        val rotation = frame.rotationDegrees
        if (rotation == 0 && !frame.mirrorHorizontally) {
            return rawBitmap
        }
        val matrix = Matrix()
        if (rotation != 0) matrix.postRotate(rotation.toFloat())
        if (frame.mirrorHorizontally) matrix.postScale(-1f, 1f)
        val transformed = Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
        if (transformed !== rawBitmap) rawBitmap.recycle()
        return transformed
    }

    /**
     * Converts a CameraX RGBA_8888 ImageProxy into an upright ARGB_8888 Bitmap matching the
     * PreviewView orientation (including horizontal mirroring for the front-facing camera).
     */
    fun imageProxyToUprightBitmap(
        imageProxy: ImageProxy,
        mirrorHorizontally: Boolean,
    ): Bitmap {
        val plane = imageProxy.planes[0]
        val buffer = plane.buffer
        buffer.rewind()

        val width = imageProxy.width
        val height = imageProxy.height
        val pixelStride = plane.pixelStride.coerceAtLeast(4)
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * width

        val rawBitmap = if (rowPadding == 0 && pixelStride == 4) {
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                it.copyPixelsFromBuffer(buffer)
            }
        } else {
            val scratch = frameScratch.get()!!
            val tightLen = width * height * 4
            val tightBytes = scratch.obtainTightBytes(tightLen)
            val rowScratch = scratch.obtainRowScratch(rowStride)
            val totalRemaining = buffer.remaining()
            var dstOffset = 0
            for (y in 0 until height) {
                val srcOffset = y * rowStride
                if (srcOffset >= totalRemaining) break
                val toRead = minOf(rowStride, totalRemaining - srcOffset)
                buffer.position(srcOffset)
                buffer.get(rowScratch, 0, toRead)
                if (pixelStride == 4) {
                    val copyLen = minOf(width * 4, toRead)
                    System.arraycopy(rowScratch, 0, tightBytes, dstOffset, copyLen)
                    dstOffset += width * 4
                } else {
                    for (x in 0 until width) {
                        val pIdx = x * pixelStride
                        if (pIdx + 3 < toRead) {
                            tightBytes[dstOffset++] = rowScratch[pIdx]
                            tightBytes[dstOffset++] = rowScratch[pIdx + 1]
                            tightBytes[dstOffset++] = rowScratch[pIdx + 2]
                            tightBytes[dstOffset++] = rowScratch[pIdx + 3]
                        } else {
                            dstOffset += 4
                        }
                    }
                }
            }
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                it.copyPixelsFromBuffer(ByteBuffer.wrap(tightBytes, 0, tightLen))
            }
        }

        val rotation = imageProxy.imageInfo.rotationDegrees
        if (rotation == 0 && !mirrorHorizontally) {
            return rawBitmap
        }

        val matrix = frameScratch.get()!!.matrix
        matrix.reset()
        if (rotation != 0) {
            matrix.postRotate(rotation.toFloat())
        }
        if (mirrorHorizontally) {
            matrix.postScale(-1f, 1f)
        }
        val transformed = Bitmap.createBitmap(
            rawBitmap,
            0,
            0,
            rawBitmap.width,
            rawBitmap.height,
            matrix,
            true,
        )
        if (transformed !== rawBitmap) {
            rawBitmap.recycle()
        }
        return transformed
    }
}
