package com.example.engine

import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.LineCrossingConfig
import com.example.model.LineDirectionMode
import com.example.model.NormalizedBox
import com.example.model.NormalizedPoint
import com.example.model.ZoneDirectionMode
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
        var confirmedLineSide: Int = 0,
        var lineAnchor: NormalizedPoint? = null,
        var wasInsideZone: Boolean = false,
        var pendingZoneFlipCount: Int = 0,
        var insideZoneSinceMs: Long? = null,
    )

    private var nextTrackId = 101
    private val activeTracks = mutableListOf<TrackState>()
    private var lineInCount = 0
    private var lineOutCount = 0
    private var zoneEnterCount = 0
    private var zoneExitCount = 0
    private var totalObjectsSeen = 0
    private val completedDwellsMs = ArrayDeque<Long>()
    private var lastLineStart: NormalizedPoint? = null
    private var lastLineEnd: NormalizedPoint? = null
    private var lastZoneVertices: List<NormalizedPoint>? = null

    @Synchronized
    fun resetAnalytics() {
        activeTracks.clear()
        nextTrackId = 101
        lineInCount = 0
        lineOutCount = 0
        zoneEnterCount = 0
        zoneExitCount = 0
        totalObjectsSeen = 0
        completedDwellsMs.clear()
        lastLineStart = null
        lastLineEnd = null
        lastZoneVertices = null
    }

    @Synchronized
    fun processFrame(
        rawDetections: List<DetectionResult>,
        lineConfig: LineCrossingConfig,
        zoneConfig: ZonePolygonConfig,
        nowMs: Long = System.currentTimeMillis(),
        enableTracking: Boolean = true,
        includeTrajectories: Boolean = true,
        computeStaticSummary: Boolean = true,
    ): Pair<List<DetectionResult>, AnalyticsSnapshot> {
        if (!enableTracking) {
            val withZone = if (!zoneConfig.enabled && rawDetections.all { !it.inZone }) {
                rawDetections
            } else {
                rawDetections.map { det ->
                    val center = NormalizedPoint(det.box.centerX, det.box.centerY)
                    det.copy(inZone = zoneConfig.enabled && isPointInPolygon(center, zoneConfig.vertices))
                }
            }
            val zoneOcc = if (zoneConfig.enabled) withZone.count { it.inZone } else 0
            val primaryLabel = if (computeStaticSummary && withZone.isNotEmpty()) {
                withZone.groupBy { it.label }.maxByOrNull { it.value.size }?.key ?: "Objects"
            } else {
                "Objects"
            }
            val snapshot = buildSnapshot(
                trackedCount = withZone.size,
                zoneOcc = zoneOcc,
                primaryLabel = primaryLabel,
                lineConfig = lineConfig,
                zoneConfig = zoneConfig,
                nowMs = nowMs,
            )
            return withZone to snapshot
        }

        // Re-anchor line crossing sides if user toggled or dragged line endpoints
        val lineGeometryChanged = !lineConfig.enabled ||
            lastLineStart == null || lastLineEnd == null ||
            abs(lastLineStart!!.x - lineConfig.start.x) > 0.002f ||
            abs(lastLineStart!!.y - lineConfig.start.y) > 0.002f ||
            abs(lastLineEnd!!.x - lineConfig.end.x) > 0.002f ||
            abs(lastLineEnd!!.y - lineConfig.end.y) > 0.002f
        if (lineGeometryChanged) {
            for (tr in activeTracks) {
                if (lineConfig.enabled) {
                    val c = NormalizedPoint(tr.box.centerX, tr.box.centerY)
                    val side = signedLineSide(c, lineConfig.start, lineConfig.end, LINE_SIDE_DEADBAND)
                    tr.confirmedLineSide = side
                    tr.lineAnchor = if (side != 0) c else null
                } else {
                    tr.confirmedLineSide = 0
                    tr.lineAnchor = null
                }
            }
            lastLineStart = if (lineConfig.enabled) lineConfig.start else null
            lastLineEnd = if (lineConfig.enabled) lineConfig.end else null
        }

        // Re-sync zone occupancy state silently if user toggled zone or reshaped polygon corners
        val zoneGeometryChanged = !zoneConfig.enabled ||
            lastZoneVertices == null ||
            lastZoneVertices!!.size != zoneConfig.vertices.size ||
            lastZoneVertices!!.indices.any { idx ->
                abs(lastZoneVertices!![idx].x - zoneConfig.vertices[idx].x) > 0.002f ||
                    abs(lastZoneVertices!![idx].y - zoneConfig.vertices[idx].y) > 0.002f
            }
        if (zoneGeometryChanged) {
            for (tr in activeTracks) {
                if (zoneConfig.enabled) {
                    val c = NormalizedPoint(tr.box.centerX, tr.box.centerY)
                    val inside = isPointInPolygon(c, zoneConfig.vertices)
                    tr.wasInsideZone = inside
                    tr.pendingZoneFlipCount = 0
                    tr.insideZoneSinceMs = if (inside) (tr.insideZoneSinceMs ?: nowMs) else null
                } else {
                    tr.wasInsideZone = false
                    tr.pendingZoneFlipCount = 0
                    tr.insideZoneSinceMs = null
                }
            }
            lastZoneVertices = if (zoneConfig.enabled) zoneConfig.vertices.toList() else null
        }

        val matchedTrackIndices = HashSet<Int>()
        val matchedTrackIds = HashSet<Int>()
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
            matchedTrackIds.add(track.id)
            val det = rawDetections[c.detIdx]
            val newCenter = NormalizedPoint(det.box.centerX, det.box.centerY)

            track.box = det.box
            track.label = det.label
            track.classId = det.classId
            track.missedFrames = 0
            track.trajectory.addLast(newCenter)
            if (track.trajectory.size > 24) track.trajectory.removeFirst()

            // Directed line crossing check with perpendicular deadband hysteresis
            if (lineConfig.enabled) {
                val currentSide = signedLineSide(newCenter, lineConfig.start, lineConfig.end, LINE_SIDE_DEADBAND)
                if (currentSide != 0) {
                    val prevSide = track.confirmedLineSide
                    val anchor = track.lineAnchor
                    if (prevSide != 0 && currentSide != prevSide && anchor != null) {
                        val rawCross = detectLineCrossing(anchor, newCenter, lineConfig.start, lineConfig.end)
                        val crossingDirection = if (lineConfig.flipDirection) -rawCross else rawCross
                        if (crossingDirection > 0 &&
                            (lineConfig.directionMode == LineDirectionMode.BIDIRECTIONAL ||
                                lineConfig.directionMode == LineDirectionMode.IN_ONLY)
                        ) {
                            lineInCount++
                        } else if (crossingDirection < 0 &&
                            (lineConfig.directionMode == LineDirectionMode.BIDIRECTIONAL ||
                                lineConfig.directionMode == LineDirectionMode.OUT_ONLY)
                        ) {
                            lineOutCount++
                        }
                    }
                    track.confirmedLineSide = currentSide
                    track.lineAnchor = newCenter
                }
            }

            // Polygon zone dwell & directional enter/exit tracking with edge-jitter hysteresis
            if (zoneConfig.enabled) {
                val rawInside = isPointInPolygon(newCenter, zoneConfig.vertices)
                val wasInside = track.wasInsideZone
                if (rawInside != wasInside) {
                    val edgeDist = minDistanceToPolygonEdges(newCenter, zoneConfig.vertices)
                    if (edgeDist >= ZONE_EDGE_HYSTERESIS || track.pendingZoneFlipCount >= 1) {
                        track.pendingZoneFlipCount = 0
                        track.wasInsideZone = rawInside
                        if (rawInside) {
                            track.insideZoneSinceMs = nowMs
                            if (zoneConfig.directionMode == ZoneDirectionMode.ENTER_AND_EXIT ||
                                zoneConfig.directionMode == ZoneDirectionMode.ENTER_ONLY
                            ) {
                                zoneEnterCount++
                            }
                        } else {
                            track.insideZoneSinceMs?.let { entered ->
                                val dwell = (nowMs - entered).coerceAtLeast(0L)
                                completedDwellsMs.addLast(dwell)
                                if (completedDwellsMs.size > 50) completedDwellsMs.removeFirst()
                            }
                            track.insideZoneSinceMs = null
                            if (zoneConfig.directionMode == ZoneDirectionMode.ENTER_AND_EXIT ||
                                zoneConfig.directionMode == ZoneDirectionMode.EXIT_ONLY
                            ) {
                                zoneExitCount++
                            }
                        }
                    } else {
                        track.pendingZoneFlipCount++
                    }
                } else {
                    track.pendingZoneFlipCount = 0
                    if (rawInside && track.insideZoneSinceMs == null) {
                        track.insideZoneSinceMs = nowMs
                    }
                }
            } else {
                track.wasInsideZone = false
                track.pendingZoneFlipCount = 0
                track.insideZoneSinceMs = null
            }

            trackAssignments[c.detIdx] = track
        }

        // Age unmatched tracks using immutable matchedTrackIds (safe under iterator.remove())
        val iterator = activeTracks.iterator()
        while (iterator.hasNext()) {
            val tr = iterator.next()
            if (tr.id !in matchedTrackIds) {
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
            val initialSide = if (lineConfig.enabled) {
                signedLineSide(center, lineConfig.start, lineConfig.end, LINE_SIDE_DEADBAND)
            } else {
                0
            }
            val startsInside = zoneConfig.enabled && isPointInPolygon(center, zoneConfig.vertices)
            val newTrack = TrackState(
                id = nextTrackId++,
                box = det.box,
                classId = det.classId,
                label = det.label,
                missedFrames = 0,
                trajectory = ArrayDeque<NormalizedPoint>().apply { addLast(center) },
                confirmedLineSide = initialSide,
                lineAnchor = if (initialSide != 0) center else null,
                wasInsideZone = startsInside,
                pendingZoneFlipCount = 0,
                insideZoneSinceMs = if (startsInside) nowMs else null,
            )
            activeTracks.add(newTrack)
            totalObjectsSeen++
            trackAssignments[di] = newTrack
        }

        val enriched = rawDetections.mapIndexed { idx, det ->
            val track = trackAssignments[idx]
            val inZone = if (zoneConfig.enabled) {
                track?.wasInsideZone ?: isPointInPolygon(
                    NormalizedPoint(det.box.centerX, det.box.centerY),
                    zoneConfig.vertices,
                )
            } else {
                false
            }
            det.copy(
                trackId = track?.id,
                trajectory = if (includeTrajectories) track?.trajectory?.toList() ?: emptyList() else emptyList(),
                inZone = inZone,
            )
        }

        val zoneOcc = if (zoneConfig.enabled) enriched.count { it.inZone } else 0
        val primaryLabel = if (computeStaticSummary && enriched.isNotEmpty()) {
            enriched.groupBy { it.label }.maxByOrNull { it.value.size }?.key ?: "Objects"
        } else {
            "Objects"
        }
        val snapshot = buildSnapshot(
            trackedCount = enriched.size,
            zoneOcc = zoneOcc,
            primaryLabel = primaryLabel,
            lineConfig = lineConfig,
            zoneConfig = zoneConfig,
            nowMs = nowMs,
        )
        return enriched to snapshot
    }

    private fun buildSnapshot(
        trackedCount: Int,
        zoneOcc: Int,
        primaryLabel: String,
        lineConfig: LineCrossingConfig,
        zoneConfig: ZonePolygonConfig,
        nowMs: Long,
    ): AnalyticsSnapshot {
        val visibleLineIn = if (lineConfig.enabled) lineInCount else 0
        val visibleLineOut = if (lineConfig.enabled) lineOutCount else 0
        val totalLineCross = when {
            !lineConfig.enabled -> 0
            lineConfig.directionMode == LineDirectionMode.IN_ONLY -> lineInCount
            lineConfig.directionMode == LineDirectionMode.OUT_ONLY -> lineOutCount
            else -> lineInCount + lineOutCount
        }
        val visibleZoneEnter = if (zoneConfig.enabled) zoneEnterCount else 0
        val visibleZoneExit = if (zoneConfig.enabled) zoneExitCount else 0
        val totalZoneEvents = when {
            !zoneConfig.enabled -> 0
            zoneConfig.directionMode == ZoneDirectionMode.ENTER_ONLY -> zoneEnterCount
            zoneConfig.directionMode == ZoneDirectionMode.EXIT_ONLY -> zoneExitCount
            zoneConfig.directionMode == ZoneDirectionMode.OCCUPANCY_ONLY -> zoneOcc
            else -> zoneEnterCount + zoneExitCount
        }
        return AnalyticsSnapshot(
            trackedCount = trackedCount,
            lineCrossIn = visibleLineIn,
            lineCrossOut = visibleLineOut,
            totalLineCross = totalLineCross,
            zoneOccupancy = if (zoneConfig.enabled) zoneOcc else 0,
            zoneEnterCount = visibleZoneEnter,
            zoneExitCount = visibleZoneExit,
            totalZoneEvents = totalZoneEvents,
            zoneDwellAvgSec = if (zoneConfig.enabled) computeDwellAvgSec(nowMs) else 0,
            totalCounted = max(totalObjectsSeen, trackedCount),
            staticCountLabel = primaryLabel.replaceFirstChar { it.uppercase() },
            staticCountValue = trackedCount,
        )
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
        private const val LINE_SIDE_DEADBAND = 0.012f
        private const val ZONE_EDGE_HYSTERESIS = 0.008f

        private fun hypot(dx: Float, dy: Float): Float = sqrt(dx * dx + dy * dy)

        /**
         * Returns +1 if [point] is beyond +[deadband] on the IN side, -1 if beyond -[deadband]
         * on the OUT side, or 0 inside the hysteresis band / degenerate line.
         */
        fun signedLineSide(
            point: NormalizedPoint,
            lineA: NormalizedPoint,
            lineB: NormalizedPoint,
            deadband: Float = LINE_SIDE_DEADBAND,
        ): Int {
            val dx = lineB.x - lineA.x
            val dy = lineB.y - lineA.y
            val len = hypot(dx, dy)
            if (len < 1e-4f) return 0
            val signedPerp = (dx * (point.y - lineA.y) - dy * (point.x - lineA.x)) / len
            return when {
                signedPerp > deadband -> 1
                signedPerp < -deadband -> -1
                else -> 0
            }
        }

        fun minDistanceToPolygonEdges(point: NormalizedPoint, vertices: List<NormalizedPoint>): Float {
            if (vertices.size < 3) return 0f
            var minDist = Float.MAX_VALUE
            var j = vertices.size - 1
            for (i in vertices.indices) {
                val a = vertices[j]
                val b = vertices[i]
                val vx = b.x - a.x
                val vy = b.y - a.y
                val lenSq = vx * vx + vy * vy
                val proj = if (lenSq > 1e-8f) {
                    (((point.x - a.x) * vx + (point.y - a.y) * vy) / lenSq).coerceIn(0f, 1f)
                } else {
                    0f
                }
                val cx = a.x + proj * vx
                val cy = a.y + proj * vy
                val d = hypot(point.x - cx, point.y - cy)
                if (d < minDist) minDist = d
                j = i
            }
            return if (minDist == Float.MAX_VALUE) 0f else minDist
        }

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
