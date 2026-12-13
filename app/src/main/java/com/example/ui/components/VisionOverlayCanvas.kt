package com.example.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedPoint
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import com.example.ui.theme.InterFontFamily
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBlue
import com.example.ui.theme.VisionCoral
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionTextPrimary
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

private val BOX_PALETTE = listOf(
    VisionCyan,
    VisionEmerald,
    VisionCoral,
    VisionBlue,
    VisionAmber,
)

private val COCO_SKELETON = listOf(
    0 to 1, 0 to 2, 1 to 3, 2 to 4,
    5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10,
    5 to 11, 6 to 12, 11 to 12,
    11 to 13, 13 to 15, 12 to 14, 14 to 16,
)

data class ViewportTransform(
    val offsetX: Float,
    val offsetY: Float,
    val scaledW: Float,
    val scaledH: Float,
) {
    fun toScreen(nx: Float, ny: Float): Offset =
        Offset(offsetX + nx * scaledW, offsetY + ny * scaledH)

    fun toNormalized(sx: Float, sy: Float): NormalizedPoint {
        val nx = if (scaledW > 0f) ((sx - offsetX) / scaledW).coerceIn(0f, 1f) else 0.5f
        val ny = if (scaledH > 0f) ((sy - offsetY) / scaledH).coerceIn(0f, 1f) else 0.5f
        return NormalizedPoint(nx, ny)
    }
}

fun computeViewportTransform(
    canvasWidth: Float,
    canvasHeight: Float,
    imageWidth: Int,
    imageHeight: Int,
    isFillCenter: Boolean,
): ViewportTransform {
    if (canvasWidth <= 0f || canvasHeight <= 0f || imageWidth <= 0 || imageHeight <= 0) {
        return ViewportTransform(0f, 0f, canvasWidth, canvasHeight)
    }
    val sx = canvasWidth / imageWidth.toFloat()
    val sy = canvasHeight / imageHeight.toFloat()
    val scale = if (isFillCenter) max(sx, sy) else min(sx, sy)
    val scaledW = imageWidth * scale
    val scaledH = imageHeight * scale
    val offsetX = (canvasWidth - scaledW) * 0.5f
    val offsetY = (canvasHeight - scaledH) * 0.5f
    return ViewportTransform(offsetX, offsetY, scaledW, scaledH)
}

@Composable
fun VisionOverlayCanvas(
    detections: List<DetectionResult>,
    sourceWidth: Int,
    sourceHeight: Int,
    isFillCenter: Boolean,
    taskMode: VisionTaskMode,
    showTrajectories: Boolean,
    showZoneAndLine: Boolean,
    lineConfig: LineCrossingConfig,
    zoneConfig: ZonePolygonConfig,
    analytics: AnalyticsSnapshot,
    onDragZoneVertex: ((Int, NormalizedPoint) -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    val textMeasurer = rememberTextMeasurer()
    val latestZone by rememberUpdatedState(zoneConfig)
    val latestOnDrag by rememberUpdatedState(onDragZoneVertex)
    var activeVertexIndex by remember { mutableIntStateOf(-1) }

    val dragModifier = if (showZoneAndLine && onDragZoneVertex != null) {
        Modifier.pointerInput(sourceWidth, sourceHeight, isFillCenter) {
            detectDragGestures(
                onDragStart = { startOffset ->
                    val tf = computeViewportTransform(
                        size.width.toFloat(),
                        size.height.toFloat(),
                        sourceWidth,
                        sourceHeight,
                        isFillCenter,
                    )
                    var bestIdx = -1
                    var bestDist = 72f
                    latestZone.vertices.forEachIndexed { idx, v ->
                        val p = tf.toScreen(v.x, v.y)
                        val d = hypot(p.x - startOffset.x, p.y - startOffset.y)
                        if (d < bestDist) {
                            bestDist = d
                            bestIdx = idx
                        }
                    }
                    activeVertexIndex = bestIdx
                },
                onDragEnd = { activeVertexIndex = -1 },
                onDragCancel = { activeVertexIndex = -1 },
                onDrag = { change, _ ->
                    if (activeVertexIndex >= 0) {
                        change.consume()
                        val tf = computeViewportTransform(
                            size.width.toFloat(),
                            size.height.toFloat(),
                            sourceWidth,
                            sourceHeight,
                            isFillCenter,
                        )
                        latestOnDrag?.invoke(activeVertexIndex, tf.toNormalized(change.position.x, change.position.y))
                    }
                },
            )
        }
    } else {
        Modifier
    }

    Canvas(modifier = modifier.fillMaxSize().then(dragModifier)) {
        val tf = computeViewportTransform(
            canvasWidth = size.width,
            canvasHeight = size.height,
            imageWidth = sourceWidth,
            imageHeight = sourceHeight,
            isFillCenter = isFillCenter,
        )

        drawViewfinderReticles()

        if (showZoneAndLine || taskMode == VisionTaskMode.LINE_CROSSING) {
            drawPolygonZone(tf, zoneConfig, analytics, textMeasurer)
            drawCrossingLine(tf, lineConfig, analytics, textMeasurer)
        }

        for (det in detections) {
            val baseColor = when {
                det.isEnrolledFace -> VisionEmerald
                det.trackId != null -> VisionBlue
                else -> BOX_PALETTE[det.classId.mod(BOX_PALETTE.size)]
            }

            if (showTrajectories && det.trajectory.size >= 2) {
                drawTrajectoryPath(tf, det.trajectory, baseColor)
            }

            val topLeft = tf.toScreen(det.box.left, det.box.top)
            val bottomRight = tf.toScreen(det.box.right, det.box.bottom)
            val boxW = (bottomRight.x - topLeft.x).coerceAtLeast(12f)
            val boxH = (bottomRight.y - topLeft.y).coerceAtLeast(12f)

            if (taskMode == VisionTaskMode.FACE_RECOGNITION) {
                drawCornerBracketBox(topLeft, Size(boxW, boxH), baseColor)
            } else {
                drawRect(
                    color = baseColor.copy(alpha = 0.10f),
                    topLeft = topLeft,
                    size = Size(boxW, boxH),
                )
                drawRect(
                    color = baseColor,
                    topLeft = topLeft,
                    size = Size(boxW, boxH),
                    style = Stroke(width = 2.2.dp.toPx()),
                )
            }

            if (det.keypoints.isNotEmpty()) {
                drawPoseKeypoints(tf, det)
            }

            drawDetectionLabelBadge(
                textMeasurer = textMeasurer,
                topLeft = topLeft,
                det = det,
                badgeColor = baseColor,
            )
        }
    }
}

private fun DrawScope.drawViewfinderReticles() {
    val marginX = 28.dp.toPx()
    val marginTop = 104.dp.toPx()
    val marginBottom = 164.dp.toPx()
    val cornerLen = 22.dp.toPx()
    val strokeW = 1.6.dp.toPx()
    val color = Color.White.copy(alpha = 0.45f)

    // Top-left
    drawLine(color, Offset(marginX, marginTop), Offset(marginX + cornerLen, marginTop), strokeW)
    drawLine(color, Offset(marginX, marginTop), Offset(marginX, marginTop + cornerLen), strokeW)
    // Top-right
    drawLine(color, Offset(size.width - marginX, marginTop), Offset(size.width - marginX - cornerLen, marginTop), strokeW)
    drawLine(color, Offset(size.width - marginX, marginTop), Offset(size.width - marginX, marginTop + cornerLen), strokeW)
    // Bottom-left
    val by = (size.height - marginBottom).coerceAtLeast(marginTop + 80f)
    drawLine(color, Offset(marginX, by), Offset(marginX + cornerLen, by), strokeW)
    drawLine(color, Offset(marginX, by), Offset(marginX, by - cornerLen), strokeW)
    // Bottom-right
    drawLine(color, Offset(size.width - marginX, by), Offset(size.width - marginX - cornerLen, by), strokeW)
    drawLine(color, Offset(size.width - marginX, by), Offset(size.width - marginX, by - cornerLen), strokeW)

    // Center focus reticle
    val cx = size.width * 0.5f
    val cy = size.height * 0.48f
    drawCircle(
        color = Color.White.copy(alpha = 0.30f),
        radius = 22.dp.toPx(),
        center = Offset(cx, cy),
        style = Stroke(width = 1.2.dp.toPx()),
    )
    drawCircle(
        color = VisionCyan.copy(alpha = 0.65f),
        radius = 2.5.dp.toPx(),
        center = Offset(cx, cy),
    )
}

private fun DrawScope.drawCornerBracketBox(topLeft: Offset, boxSize: Size, color: Color) {
    val len = min(boxSize.width, boxSize.height) * 0.22f
    val strokeW = 2.6.dp.toPx()
    val x1 = topLeft.x
    val y1 = topLeft.y
    val x2 = topLeft.x + boxSize.width
    val y2 = topLeft.y + boxSize.height

    drawRect(color = color.copy(alpha = 0.08f), topLeft = topLeft, size = boxSize)
    // TL
    drawLine(color, Offset(x1, y1), Offset(x1 + len, y1), strokeW, StrokeCap.Round)
    drawLine(color, Offset(x1, y1), Offset(x1, y1 + len), strokeW, StrokeCap.Round)
    // TR
    drawLine(color, Offset(x2, y1), Offset(x2 - len, y1), strokeW, StrokeCap.Round)
    drawLine(color, Offset(x2, y1), Offset(x2, y1 + len), strokeW, StrokeCap.Round)
    // BL
    drawLine(color, Offset(x1, y2), Offset(x1 + len, y2), strokeW, StrokeCap.Round)
    drawLine(color, Offset(x1, y2), Offset(x1, y2 - len), strokeW, StrokeCap.Round)
    // BR
    drawLine(color, Offset(x2, y2), Offset(x2 - len, y2), strokeW, StrokeCap.Round)
    drawLine(color, Offset(x2, y2), Offset(x2, y2 - len), strokeW, StrokeCap.Round)
}

private fun DrawScope.drawTrajectoryPath(
    tf: ViewportTransform,
    trajectory: List<NormalizedPoint>,
    color: Color,
) {
    val path = Path()
    trajectory.forEachIndexed { idx, pt ->
        val p = tf.toScreen(pt.x, pt.y)
        if (idx == 0) path.moveTo(p.x, p.y) else path.lineTo(p.x, p.y)
    }
    drawPath(
        path = path,
        color = color.copy(alpha = 0.85f),
        style = Stroke(width = 2.4.dp.toPx(), cap = StrokeCap.Round),
    )
    trajectory.lastOrNull()?.let { last ->
        drawCircle(color = color, radius = 4.dp.toPx(), center = tf.toScreen(last.x, last.y))
    }
}

private fun DrawScope.drawPoseKeypoints(tf: ViewportTransform, det: DetectionResult) {
    val kps = det.keypoints
    for ((a, b) in COCO_SKELETON) {
        if (a < kps.size && b < kps.size) {
            val ka = kps[a]
            val kb = kps[b]
            if (ka.confidence > 0.3f && kb.confidence > 0.3f) {
                drawLine(
                    color = VisionCyan.copy(alpha = 0.85f),
                    start = tf.toScreen(ka.x, ka.y),
                    end = tf.toScreen(kb.x, kb.y),
                    strokeWidth = 2.dp.toPx(),
                )
            }
        }
    }
    for (kp in kps) {
        if (kp.confidence > 0.3f) {
            drawCircle(
                color = VisionEmerald,
                radius = 3.5.dp.toPx(),
                center = tf.toScreen(kp.x, kp.y),
            )
        }
    }
}

private fun DrawScope.drawDetectionLabelBadge(
    textMeasurer: TextMeasurer,
    topLeft: Offset,
    det: DetectionResult,
    badgeColor: Color,
) {
    val titleText = when {
        det.matchedFaceName != null -> {
            val pct = ((det.matchedFaceScore ?: det.confidence) * 100).toInt()
            "Matched: ${det.matchedFaceName} ($pct%)"
        }
        det.trackId != null -> {
            val name = det.label.replaceFirstChar { it.uppercase() }
            "ID ${det.trackId} • $name [${"%.2f".format(det.confidence)}]"
        }
        else -> {
            "${det.label} [${"%.2f".format(det.confidence)}]"
        }
    }

    val measured = textMeasurer.measure(
        text = titleText,
        style = TextStyle(
            fontFamily = JetBrainsMonoFontFamily,
            fontWeight = FontWeight.SemiBold,
            fontSize = 11.sp,
            color = Color(0xFF061018),
        ),
    )

    val padH = 6.dp.toPx()
    val padV = 3.dp.toPx()
    val badgeW = measured.size.width + padH * 2
    val badgeH = measured.size.height + padV * 2
    val bx = topLeft.x.coerceIn(4f, (size.width - badgeW - 4f).coerceAtLeast(4f))
    val by = (topLeft.y - badgeH - 2f).coerceAtLeast(4f)

    drawRoundRect(
        color = badgeColor,
        topLeft = Offset(bx, by),
        size = Size(badgeW, badgeH),
        cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx()),
    )
    drawText(
        textLayoutResult = measured,
        topLeft = Offset(bx + padH, by + padV),
        color = Color(0xFF061018),
    )

    if (det.isEnrolledFace) {
        val enrolledMeasured = textMeasurer.measure(
            text = "ENROLLED",
            style = TextStyle(
                fontFamily = InterFontFamily,
                fontWeight = FontWeight.Bold,
                fontSize = 9.sp,
                color = VisionEmerald,
            ),
        )
        val ey = (by + badgeH + 3.dp.toPx())
        drawRoundRect(
            color = Color(0xBA1E3A34),
            topLeft = Offset(bx, ey),
            size = Size(enrolledMeasured.size.width + padH * 1.5f, enrolledMeasured.size.height + 4.dp.toPx()),
            cornerRadius = CornerRadius(4.dp.toPx(), 4.dp.toPx()),
        )
        drawText(
            textLayoutResult = enrolledMeasured,
            topLeft = Offset(bx + padH * 0.75f, ey + 2.dp.toPx()),
            color = VisionEmerald,
        )
    }
}

private fun DrawScope.drawCrossingLine(
    tf: ViewportTransform,
    lineConfig: LineCrossingConfig,
    analytics: AnalyticsSnapshot,
    textMeasurer: TextMeasurer,
) {
    val p1 = tf.toScreen(lineConfig.start.x, lineConfig.start.y)
    val p2 = tf.toScreen(lineConfig.end.x, lineConfig.end.y)
    val mid = Offset((p1.x + p2.x) * 0.5f, (p1.y + p2.y) * 0.5f)

    // Glow + crisp line
    drawLine(
        color = VisionCyan.copy(alpha = 0.28f),
        start = p1,
        end = p2,
        strokeWidth = 7.dp.toPx(),
        cap = StrokeCap.Round,
    )
    drawLine(
        color = VisionCyan,
        start = p1,
        end = p2,
        strokeWidth = 2.6.dp.toPx(),
        cap = StrokeCap.Round,
    )
    drawCircle(color = VisionCyan, radius = 4.5.dp.toPx(), center = p1)
    drawCircle(color = VisionCyan, radius = 4.5.dp.toPx(), center = p2)

    // Bidirectional perpendicular arrows
    val angle = atan2((p2.y - p1.y).toDouble(), (p2.x - p1.x).toDouble())
    val perpAngle = angle - Math.PI / 2.0
    val arrowLen = 22.dp.toPx()
    val aStart = Offset(
        mid.x - (cos(perpAngle) * arrowLen).toFloat(),
        mid.y - (sin(perpAngle) * arrowLen).toFloat(),
    )
    val aEnd = Offset(
        mid.x + (cos(perpAngle) * arrowLen).toFloat(),
        mid.y + (sin(perpAngle) * arrowLen).toFloat(),
    )
    drawLine(VisionCyan, aStart, aEnd, 2.dp.toPx(), StrokeCap.Round)

    val label = "↑ IN: ${analytics.lineCrossIn} | ↓ OUT: ${analytics.lineCrossOut}"
    val measured = textMeasurer.measure(
        text = label,
        style = TextStyle(
            fontFamily = JetBrainsMonoFontFamily,
            fontWeight = FontWeight.SemiBold,
            fontSize = 11.sp,
            color = VisionTextPrimary,
        ),
    )
    val padH = 10.dp.toPx()
    val padV = 5.dp.toPx()
    val pillW = measured.size.width + padH * 2
    val pillH = measured.size.height + padV * 2
    val pillTopLeft = Offset(
        (mid.x - pillW * 0.5f).coerceIn(8f, (size.width - pillW - 8f).coerceAtLeast(8f)),
        (mid.y - arrowLen - pillH - 8.dp.toPx()).coerceAtLeast(8f),
    )
    drawRoundRect(
        color = Color(0xA8475569),
        topLeft = pillTopLeft,
        size = Size(pillW, pillH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
    )
    drawRoundRect(
        color = VisionCyan.copy(alpha = 0.6f),
        topLeft = pillTopLeft,
        size = Size(pillW, pillH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
        style = Stroke(width = 1.dp.toPx()),
    )
    drawText(
        textLayoutResult = measured,
        topLeft = Offset(pillTopLeft.x + padH, pillTopLeft.y + padV),
        color = VisionTextPrimary,
    )
}

private fun DrawScope.drawPolygonZone(
    tf: ViewportTransform,
    zoneConfig: ZonePolygonConfig,
    analytics: AnalyticsSnapshot,
    textMeasurer: TextMeasurer,
) {
    if (zoneConfig.vertices.size < 3) return
    val screenPts = zoneConfig.vertices.map { tf.toScreen(it.x, it.y) }
    val path = Path().apply {
        moveTo(screenPts.first().x, screenPts.first().y)
        for (i in 1 until screenPts.size) {
            lineTo(screenPts[i].x, screenPts[i].y)
        }
        close()
    }

    drawPath(
        path = path,
        color = VisionAmber.copy(alpha = 0.24f),
    )
    drawPath(
        path = path,
        color = VisionAmber,
        style = Stroke(
            width = 2.2.dp.toPx(),
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(14f, 10f), 0f),
        ),
    )

    // Draggable vertex handles
    for (pt in screenPts) {
        drawCircle(color = Color(0xFF334155), radius = 6.dp.toPx(), center = pt)
        drawCircle(color = VisionAmber, radius = 4.dp.toPx(), center = pt)
    }

    val cx = screenPts.map { it.x }.average().toFloat()
    val cy = screenPts.map { it.y }.average().toFloat()
    val maxY = screenPts.maxOf { it.y }

    val zoneTitle = textMeasurer.measure(
        text = "${zoneConfig.name}\n(${zoneConfig.subtitle})",
        style = TextStyle(
            fontFamily = InterFontFamily,
            fontWeight = FontWeight.Bold,
            fontSize = 12.sp,
            color = Color(0xFFFEF3C7),
        ),
    )
    drawText(
        textLayoutResult = zoneTitle,
        topLeft = Offset(cx - zoneTitle.size.width * 0.5f, cy - zoneTitle.size.height * 0.5f),
        color = Color(0xFFFEF3C7),
    )

    val statusText = "Zone A: ${analytics.zoneOccupancy} inside • Dwell Avg: ${analytics.zoneDwellAvgSec}s"
    val measured = textMeasurer.measure(
        text = statusText,
        style = TextStyle(
            fontFamily = JetBrainsMonoFontFamily,
            fontWeight = FontWeight.SemiBold,
            fontSize = 11.sp,
            color = Color(0xFFFEF3C7),
        ),
    )
    val padH = 10.dp.toPx()
    val padV = 5.dp.toPx()
    val pillW = measured.size.width + padH * 2
    val pillH = measured.size.height + padV * 2
    val px = (cx - pillW * 0.5f).coerceIn(8f, (size.width - pillW - 8f).coerceAtLeast(8f))
    val py = (maxY + 8.dp.toPx()).coerceAtMost(size.height - pillH - 8.dp.toPx())
    drawRoundRect(
        color = Color(0xA8475569),
        topLeft = Offset(px, py),
        size = Size(pillW, pillH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
    )
    drawRoundRect(
        color = VisionAmber.copy(alpha = 0.65f),
        topLeft = Offset(px, py),
        size = Size(pillW, pillH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
        style = Stroke(width = 1.dp.toPx()),
    )
    drawText(
        textLayoutResult = measured,
        topLeft = Offset(px + padH, py + padV),
        color = Color(0xFFFEF3C7),
    )
}
