package com.example.engine

import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.ZonePolygonConfig
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class VisionTrackerAndAnalytics {

    private data class TrackState(
        val id: Int,
        var box: NormalizedBox,
        var classId: Int,
        var label: String,
        var missedFrames: Int = 0,
        val trajectory: ArrayDeque<NormalizedPoint> = ArrayDeque(),
        var lastSide: Float = 0f,
        var insideZoneSinceMs: Long? = null,
    )

    private var nextTrackId = 101
    private val activeTracks = mutableListOf<TrackState>()
    private var lineInCount = 0
    private var lineOutCount = 0
    private var totalObjectsSeen = 0
    private val completedDwellsMs = ArrayDeque<Long>()

    @Synchronized
    fun resetAnalytics() {
        activeTracks.clear()
        nextTrackId = 101
        lineInCount = 0
        lineOutCount = 0
        totalObjectsSeen = 0
        completedDwellsMs.clear()
    }

    @Synchronized
    fun processFrame(
        rawDetections: List<DetectionResult>,
        lineConfig: LineCrossingConfig,
        zoneConfig: ZonePolygonConfig,
        nowMs: Long = System.currentTimeMillis(),
        enableTracking: Boolean = true,
    ): Pair<List<DetectionResult>, AnalyticsSnapshot> {
        if (!enableTracking) {
            val withZone = rawDetections.map { det ->
                val center = NormalizedPoint(det.box.centerX, det.box.centerY)
                det.copy(inZone = isPointInPolygon(center, zoneConfig.vertices))
            }
            val zoneOcc = withZone.count { it.inZone }
            val primaryLabel = withZone.groupBy { it.label }.maxByOrNull { it.value.size }?.key ?: "Objects"
            val snapshot = AnalyticsSnapshot(
                trackedCount = withZone.size,
                lineCrossIn = lineInCount,
                lineCrossOut = lineOutCount,
                totalLineCross = lineInCount + lineOutCount,
                zoneOccupancy = zoneOcc,
                zoneDwellAvgSec = computeDwellAvgSec(nowMs),
                totalCounted = max(totalObjectsSeen, withZone.size),
                staticCountLabel = primaryLabel.replaceFirstChar { it.uppercase() },
                staticCountValue = withZone.size,
            )
            return withZone to snapshot
        }

        val matchedTrackIndices = HashSet<Int>()
        val matchedDetectionIndices = HashSet<Int>()
        val trackAssignments = arrayOfNulls<TrackState>(rawDetections.size)

        // Greedy matching combining IoU + centroid proximity
        data class MatchCandidate(val detIdx: Int, val trackIdx: Int, val score: Float)
        val candidates = mutableListOf<MatchCandidate>()

        for (di in rawDetections.indices) {
            val det = rawDetections[di]
            val dc = NormalizedPoint(det.box.centerX, det.box.centerY)
            for (ti in activeTracks.indices) {
                val track = activeTracks[ti]
                val iou = TaskOutputDecoders.computeIoU(det.box, track.box)
                val dist = hypot(dc.x - track.box.centerX, dc.y - track.box.centerY)
                val maxDist = if (det.classId == track.classId) 0.32f else 0.16f
                if (iou >= 0.10f || dist <= maxDist) {
                    val score = iou * 2.0f + (1f - dist).coerceAtLeast(0f)
                    candidates.add(MatchCandidate(di, ti, score))
                }
            }
        }

        candidates.sortByDescending { it.score }
        for (c in candidates) {
            if (c.detIdx in matchedDetectionIndices || c.trackIdx in matchedTrackIndices) continue
            matchedDetectionIndices.add(c.detIdx)
            matchedTrackIndices.add(c.trackIdx)

            val track = activeTracks[c.trackIdx]
            val det = rawDetections[c.detIdx]
            val prevCenter = NormalizedPoint(track.box.centerX, track.box.centerY)
            val newCenter = NormalizedPoint(det.box.centerX, det.box.centerY)

            track.box = det.box
            track.label = det.label
            track.classId = det.classId
            track.missedFrames = 0
            track.trajectory.addLast(newCenter)
            if (track.trajectory.size > 24) track.trajectory.removeFirst()

            // Directed line crossing check
            val crossingDirection = detectLineCrossing(prevCenter, newCenter, lineConfig.start, lineConfig.end)
            if (crossingDirection > 0) {
                lineInCount++
            } else if (crossingDirection < 0) {
                lineOutCount++
            }

            // Polygon zone dwell tracking
            val inside = isPointInPolygon(newCenter, zoneConfig.vertices)
            if (inside && track.insideZoneSinceMs == null) {
                track.insideZoneSinceMs = nowMs
            } else if (!inside && track.insideZoneSinceMs != null) {
                val dwell = (nowMs - track.insideZoneSinceMs!!).coerceAtLeast(0L)
                completedDwellsMs.addLast(dwell)
                if (completedDwellsMs.size > 50) completedDwellsMs.removeFirst()
                track.insideZoneSinceMs = null
            }

            trackAssignments[c.detIdx] = track
        }

        // Age unmatched tracks
        val iterator = activeTracks.iterator()
        while (iterator.hasNext()) {
            val tr = iterator.next()
            val idx = activeTracks.indexOf(tr)
            if (idx !in matchedTrackIndices) {
                tr.missedFrames++
                if (tr.missedFrames > 12) {
                    tr.insideZoneSinceMs?.let { entered ->
                        completedDwellsMs.addLast((nowMs - entered).coerceAtLeast(0L))
                        if (completedDwellsMs.size > 50) completedDwellsMs.removeFirst()
                    }
                    iterator.remove()
                }
            }
        }

        // Create new tracks for unmatched detections
        for (di in rawDetections.indices) {
            if (di in matchedDetectionIndices) continue
            val det = rawDetections[di]
            val center = NormalizedPoint(det.box.centerX, det.box.centerY)
            val newTrack = TrackState(
                id = nextTrackId++,
                box = det.box,
                classId = det.classId,
                label = det.label,
                missedFrames = 0,
                trajectory = ArrayDeque<NormalizedPoint>().apply { addLast(center) },
                insideZoneSinceMs = if (isPointInPolygon(center, zoneConfig.vertices)) nowMs else null,
            )
            activeTracks.add(newTrack)
            totalObjectsSeen++
            trackAssignments[di] = newTrack
        }

        val enriched = rawDetections.mapIndexed { idx, det ->
            val track = trackAssignments[idx]
            val center = NormalizedPoint(det.box.centerX, det.box.centerY)
            det.copy(
                trackId = track?.id,
                trajectory = track?.trajectory?.toList() ?: emptyList(),
                inZone = isPointInPolygon(center, zoneConfig.vertices),
            )
        }

        val zoneOcc = enriched.count { it.inZone }
        val primaryLabel = enriched.groupBy { it.label }.maxByOrNull { it.value.size }?.key ?: "Objects"
        val snapshot = AnalyticsSnapshot(
            trackedCount = enriched.size,
            lineCrossIn = lineInCount,
            lineCrossOut = lineOutCount,
            totalLineCross = lineInCount + lineOutCount,
            zoneOccupancy = zoneOcc,
            zoneDwellAvgSec = computeDwellAvgSec(nowMs),
            totalCounted = max(totalObjectsSeen, enriched.size),
            staticCountLabel = primaryLabel.replaceFirstChar { it.uppercase() },
            staticCountValue = enriched.size,
        )
        return enriched to snapshot
    }

    private fun computeDwellAvgSec(nowMs: Long): Int {
        var totalMs = 0L
        var count = 0
        for (d in completedDwellsMs) {
            totalMs += d
            count++
        }
        for (tr in activeTracks) {
            val entered = tr.insideZoneSinceMs
            if (entered != null) {
                totalMs += (nowMs - entered).coerceAtLeast(0L)
                count++
            }
        }
        return if (count == 0) 0 else ((totalMs / count) / 1000L).toInt()
    }

    companion object {
        private fun hypot(dx: Float, dy: Float): Float = sqrt(dx * dx + dy * dy)

        /**
         * Returns +1 for IN crossing, -1 for OUT crossing, 0 for no crossing.
         */
        fun detectLineCrossing(
            p1: NormalizedPoint,
            p2: NormalizedPoint,
            lineA: NormalizedPoint,
            lineB: NormalizedPoint,
        ): Int {
            val dx = lineB.x - lineA.x
            val dy = lineB.y - lineA.y
            val cross1 = dx * (p1.y - lineA.y) - dy * (p1.x - lineA.x)
            val cross2 = dx * (p2.y - lineA.y) - dy * (p2.x - lineA.x)

            // Check strict side transition
            if ((cross1 > 0f && cross2 <= 0f) || (cross1 < 0f && cross2 >= 0f)) {
                // Verify segment intersection parameter u along lineA->lineB is within [0, 1]
                val mx = p2.x - p1.x
                val my = p2.y - p1.y
                val denom = dx * my - dy * mx
                if (abs(denom) < 1e-6f) return 0
                val t = ((p1.x - lineA.x) * my - (p1.y - lineA.y) * mx) / denom
                if (t in -0.05f..1.05f) {
                    return if (cross1 < cross2) 1 else -1
                }
            }
            return 0
        }

        fun isPointInPolygon(point: NormalizedPoint, vertices: List<NormalizedPoint>): Boolean {
            if (vertices.size < 3) return false
            var inside = false
            var j = vertices.size - 1
            for (i in vertices.indices) {
                val vi = vertices[i]
                val vj = vertices[j]
                val intersect = ((vi.y > point.y) != (vj.y > point.y)) &&
                    (point.x < (vj.x - vi.x) * (point.y - vi.y) / ((vj.y - vi.y).let { if (abs(it) < 1e-6f) 1e-6f else it }) + vi.x)
                if (intersect) inside = !inside
                j = i
            }
            return inside
        }
    }
}
