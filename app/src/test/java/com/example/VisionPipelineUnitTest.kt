package com.example

import com.example.engine.LetterboxTransform
import com.example.engine.TaskOutputDecoders
import com.example.engine.VisionTrackerAndAnalytics
import com.example.model.DetectionResult
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.ZonePolygonConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionPipelineUnitTest {

    @Test
    fun letterboxTransform_mapsCoordinatesBackAccurately() {
        // 640x480 image letterboxed into 640x640 -> scale = 1.0, padX = 0, padY = 80
        val tf = LetterboxTransform(
            sourceWidth = 640,
            sourceHeight = 480,
            targetWidth = 640,
            targetHeight = 640,
            scale = 1.0f,
            padX = 0f,
            padY = 80f,
        )
        assertEquals(0.5f, tf.modelPixelToNormalizedX(320f), 0.001f)
        assertEquals(0.0f, tf.modelPixelToNormalizedY(80f), 0.001f)
        assertEquals(1.0f, tf.modelPixelToNormalizedY(560f), 0.001f)
        assertEquals(0.5f, tf.modelPixelToNormalizedY(320f), 0.001f)
    }

    @Test
    fun nms_suppressesOverlappingSameClassBoxes() {
        val boxA = DetectionResult(
            box = NormalizedBox(0.1f, 0.1f, 0.5f, 0.5f),
            label = "person",
            classId = 0,
            confidence = 0.92f,
        )
        val boxB = DetectionResult(
            box = NormalizedBox(0.12f, 0.12f, 0.51f, 0.51f),
            label = "person",
            classId = 0,
            confidence = 0.78f,
        )
        val boxC = DetectionResult(
            box = NormalizedBox(0.6f, 0.6f, 0.9f, 0.9f),
            label = "laptop",
            classId = 63,
            confidence = 0.88f,
        )
        val kept = TaskOutputDecoders.applyNms(listOf(boxA, boxB, boxC), iouThreshold = 0.45f)
        assertEquals(2, kept.size)
        assertEquals(0.92f, kept[0].confidence, 0.001f)
        assertEquals(0.88f, kept[1].confidence, 0.001f)
    }

    @Test
    fun tracker_assignsConsistentIdsAndCountsLineCrossingAndZoneOccupancy() {
        val tracker = VisionTrackerAndAnalytics()
        val line = LineCrossingConfig(
            start = NormalizedPoint(0.1f, 0.5f),
            end = NormalizedPoint(0.9f, 0.5f),
        )
        val zone = ZonePolygonConfig(
            vertices = listOf(
                NormalizedPoint(0.2f, 0.6f),
                NormalizedPoint(0.8f, 0.6f),
                NormalizedPoint(0.8f, 0.9f),
                NormalizedPoint(0.2f, 0.9f),
            ),
        )

        // Frame 1: object above line (y = 0.35..0.45)
        val f1 = listOf(
            DetectionResult(NormalizedBox(0.4f, 0.35f, 0.6f, 0.45f), "person", 0, 0.95f)
        )
        val (d1, a1) = tracker.processFrame(f1, line, zone, nowMs = 1000L, enableTracking = true)
        val trackId = d1.first().trackId
        assertTrue(trackId != null)
        assertEquals(0, a1.totalLineCross)
        assertEquals(0, a1.zoneOccupancy)

        // Frame 2: object crosses line and enters Zone A (y = 0.62..0.78)
        val f2 = listOf(
            DetectionResult(NormalizedBox(0.4f, 0.62f, 0.6f, 0.78f), "person", 0, 0.94f)
        )
        val (d2, a2) = tracker.processFrame(f2, line, zone, nowMs = 4000L, enableTracking = true)
        assertEquals(trackId, d2.first().trackId)
        assertTrue(d2.first().inZone)
        assertEquals(1, a2.totalLineCross)
        assertEquals(1, a2.zoneOccupancy)

        // Frame 3: stays in zone for 3 more seconds -> dwell = 3s
        val (d3, a3) = tracker.processFrame(f2, line, zone, nowMs = 7000L, enableTracking = true)
        assertTrue(d3.first().inZone)
        assertEquals(3, a3.zoneDwellAvgSec)
    }

    @Test
    fun polygonRayCasting_correctlyDistinguishesInsideAndOutside() {
        val poly = listOf(
            NormalizedPoint(0.2f, 0.2f),
            NormalizedPoint(0.8f, 0.2f),
            NormalizedPoint(0.8f, 0.8f),
            NormalizedPoint(0.2f, 0.8f),
        )
        assertTrue(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.5f, 0.5f), poly))
        assertFalse(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.1f, 0.5f), poly))
        assertFalse(VisionTrackerAndAnalytics.isPointInPolygon(NormalizedPoint(0.9f, 0.9f), poly))
    }
}
