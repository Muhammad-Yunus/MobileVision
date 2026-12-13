package com.example.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy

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

        val rawBitmap = if (rowPadding == 0) {
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
                it.copyPixelsFromBuffer(buffer)
            }
        } else {
            val paddedWidth = rowStride / pixelStride
            val padded = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
            padded.copyPixelsFromBuffer(buffer)
            val cropped = Bitmap.createBitmap(padded, 0, 0, width, height)
            padded.recycle()
            cropped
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
