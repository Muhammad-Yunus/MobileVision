package com.example.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer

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
            // Reuse scratch arrays across frames & copy row-by-row safely without assuming trailing padding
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
