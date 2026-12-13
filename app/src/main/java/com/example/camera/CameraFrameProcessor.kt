package com.example.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer

object CameraFrameProcessor {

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
            // Copy row-by-row safely without assuming trailing padding bytes exist after the last row
            val tightBytes = ByteArray(width * height * 4)
            val rowScratch = ByteArray(rowStride)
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
                it.copyPixelsFromBuffer(ByteBuffer.wrap(tightBytes))
            }
        }

        val rotation = imageProxy.imageInfo.rotationDegrees
        if (rotation == 0 && !mirrorHorizontally) {
            return rawBitmap
        }

        val matrix = Matrix()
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
