package com.example.ui.components

import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.res.ResourcesCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.model.AnalyticsSnapshot
import com.example.model.DetectionResult
import com.example.model.LineCrossingConfig
import com.example.model.NormalizedPoint
import com.example.model.VisionOverlayState
import com.example.model.VisionTaskMode
import com.example.model.ZonePolygonConfig
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBlue
import com.example.ui.theme.VisionCoral
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionTextPrimary
import java.util.Locale
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlinx.coroutines.flow.StateFlow

private val BOX_PALETTE_ARGB = intArrayOf(
    VisionCyan.toArgb(),
    VisionEmerald.toArgb(),
    VisionCoral.toArgb(),
    VisionBlue.toArgb(),
    VisionAmber.toArgb(),
)

private val COCO_SKELETON = arrayOf(
    intArrayOf(0, 1), intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(2, 4),
    intArrayOf(5, 6), intArrayOf(5, 7), intArrayOf(7, 9), intArrayOf(6, 8), intArrayOf(8, 10),
    intArrayOf(5, 11), intArrayOf(6, 12), intArrayOf(11, 12),
    intArrayOf(11, 13), intArrayOf(13, 15), intArrayOf(12, 14), intArrayOf(14, 16),
)

data class ViewportTransform(
    val offsetX: Float,
    val offsetY: Float,
    val scaledW: Float,
    val scaledH: Float,
) {
    fun screenX(nx: Float): Float = offsetX + nx * scaledW
    fun screenY(ny: Float): Float = offsetY + ny * scaledH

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

/**
 * Pre-allocated native Canvas Paints, Paths, and RectFs so draw passes execute in microseconds
 * with zero per-frame TextMeasurer layouts or object allocations.
 */
private class OverlayNativePaints(
    density: Density,
    monoTypeface: Typeface,
    interTypeface: Typeface,
) {
    val px1: Float
    val reticleMarginX: Float
    val reticleMarginTop: Float
    val reticleMarginBottom: Float
    val reticleCornerLen: Float
    val reticleRadius: Float
    val reticleDotRadius: Float
    val padH: Float
    val padV: Float
    val pillPadH: Float
    val pillPadV: Float
    val badgeRadius: Float
    val pillRadius: Float
    val arrowLen: Float
    val vertexOuterRadius: Float
    val vertexInnerRadius: Float
    val lineDotRadius: Float
    val trajDotRadius: Float
    val keypointRadius: Float
    val enrolledChipPadV: Float

    val reticleStrokePaint: Paint
    val reticleDotPaint: Paint
    val boxFillPaint: Paint
    val boxStrokePaint: Paint
    val bracketStrokePaint: Paint
    val trajStrokePaint: Paint
    val kpLinePaint: Paint
    val kpDotPaint: Paint
    val solidFillPaint: Paint
    val pillStrokePaint: Paint
    val badgeTextPaint: Paint
    val enrolledTextPaint: Paint
    val zoneFillPaint: Paint
    val zoneDashPaint: Paint
    val zoneTitlePaint: Paint
    val zoneStatusPaint: Paint
    val lineGlowPaint: Paint
    val lineCorePaint: Paint
    val lineArrowPaint: Paint
    val lineLabelPaint: Paint

    val reusablePath = Path()
    val reusableRect = RectF()

    init {
        with(density) {
            px1 = 1.dp.toPx()
            reticleMarginX = 28.dp.toPx()
            reticleMarginTop = 104.dp.toPx()
            reticleMarginBottom = 164.dp.toPx()
            reticleCornerLen = 22.dp.toPx()
            reticleRadius = 22.dp.toPx()
            reticleDotRadius = 2.5.dp.toPx()
            padH = 6.dp.toPx()
            padV = 3.dp.toPx()
            pillPadH = 10.dp.toPx()
            pillPadV = 5.dp.toPx()
            badgeRadius = 5.dp.toPx()
            pillRadius = 8.dp.toPx()
            arrowLen = 22.dp.toPx()
            vertexOuterRadius = 6.dp.toPx()
            vertexInnerRadius = 4.dp.toPx()
            lineDotRadius = 4.5.dp.toPx()
            trajDotRadius = 4.dp.toPx()
            keypointRadius = 3.5.dp.toPx()
            enrolledChipPadV = 2.dp.toPx()

            reticleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 1.6.dp.toPx()
                color = Color.White.copy(alpha = 0.45f).toArgb()
            }
            reticleDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
                color = VisionCyan.copy(alpha = 0.65f).toArgb()
            }
            boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
            }
            boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.2.dp.toPx()
            }
            bracketStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.6.dp.toPx()
                strokeCap = Paint.Cap.ROUND
            }
            trajStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.4.dp.toPx()
                strokeCap = Paint.Cap.ROUND
            }
            kpLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.dp.toPx()
                color = VisionCyan.copy(alpha = 0.85f).toArgb()
            }
            kpDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
                color = VisionEmerald.toArgb()
            }
            solidFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
            }
            pillStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 1.dp.toPx()
            }
            badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = monoTypeface
                textSize = 11.sp.toPx()
                color = 0xFF061018.toInt()
            }
            enrolledTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = interTypeface
                textSize = 9.sp.toPx()
                color = VisionEmerald.toArgb()
            }
            zoneFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
                color = VisionAmber.copy(alpha = 0.24f).toArgb()
            }
            zoneDashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.2.dp.toPx()
                color = VisionAmber.toArgb()
                pathEffect = DashPathEffect(floatArrayOf(14f, 10f), 0f)
            }
            zoneTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = interTypeface
                textSize = 12.sp.toPx()
                color = 0xFFFEF3C7.toInt()
                textAlign = Paint.Align.CENTER
            }
            zoneStatusPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = monoTypeface
                textSize = 11.sp.toPx()
                color = 0xFFFEF3C7.toInt()
            }
            lineGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 7.dp.toPx()
                strokeCap = Paint.Cap.ROUND
                color = VisionCyan.copy(alpha = 0.28f).toArgb()
            }
            lineCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.6.dp.toPx()
                strokeCap = Paint.Cap.ROUND
                color = VisionCyan.toArgb()
            }
            lineArrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 2.dp.toPx()
                strokeCap = Paint.Cap.ROUND
                color = VisionCyan.toArgb()
            }
            lineLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = monoTypeface
                textSize = 11.sp.toPx()
                color = VisionTextPrimary.toArgb()
            }
        }
    }
}

@Composable
fun VisionOverlayCanvas(
    overlayStateFlow: StateFlow<VisionOverlayState>,
    staticSourceWidth: Int,
    staticSourceHeight: Int,
    isFillCenter: Boolean,
    taskMode: VisionTaskMode,
    showTrajectories: Boolean,
    showZoneAndLine: Boolean,
    lineConfig: LineCrossingConfig,
    zoneConfig: ZonePolygonConfig,
    onDragZoneVertex: ((Int, NormalizedPoint) -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    // Kept as a State<VisionOverlayState> object (without `by` delegation) and read ONLY inside
    // Canvas DrawScope and pointerInput gestures so frame updates trigger Draw-phase invalidation only,
    // completely bypassing Compose Composition and Layout.
    val liveOverlayState = overlayStateFlow.collectAsStateWithLifecycle()

    val context = LocalContext.current
    val density = LocalDensity.current
    val paints = remember(density, context) {
        val mono = runCatching { ResourcesCompat.getFont(context, R.font.jetbrains_mono) }
            .getOrNull() ?: Typeface.MONOSPACE
        val inter = runCatching { ResourcesCompat.getFont(context, R.font.inter) }
            .getOrNull() ?: Typeface.DEFAULT_BOLD
        OverlayNativePaints(
            density = density,
            monoTypeface = Typeface.create(mono, Typeface.BOLD),
            interTypeface = Typeface.create(inter, Typeface.BOLD),
        )
    }

    val latestZone by rememberUpdatedState(zoneConfig)
    val latestOnDrag by rememberUpdatedState(onDragZoneVertex)
    val latestIsFill by rememberUpdatedState(isFillCenter)
    val latestStaticW by rememberUpdatedState(staticSourceWidth)
    val latestStaticH by rememberUpdatedState(staticSourceHeight)
    var activeVertexIndex by remember { mutableIntStateOf(-1) }

    val dragModifier = if (showZoneAndLine && onDragZoneVertex != null) {
        Modifier.pointerInput(Unit) {
            detectDragGestures(
                onDragStart = { startOffset ->
                    val live = liveOverlayState.value
                    val srcW = (if (latestIsFill) live.liveFrameWidth else latestStaticW).coerceAtLeast(1)
                    val srcH = (if (latestIsFill) live.liveFrameHeight else latestStaticH).coerceAtLeast(1)
                    val tf = computeViewportTransform(
                        size.width.toFloat(),
                        size.height.toFloat(),
                        srcW,
                        srcH,
                        latestIsFill,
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
                        val live = liveOverlayState.value
                        val srcW = (if (latestIsFill) live.liveFrameWidth else latestStaticW).coerceAtLeast(1)
                        val srcH = (if (latestIsFill) live.liveFrameHeight else latestStaticH).coerceAtLeast(1)
                        val tf = computeViewportTransform(
                            size.width.toFloat(),
                            size.height.toFloat(),
                            srcW,
                            srcH,
                            latestIsFill,
                        )
                        latestOnDrag?.invoke(activeVertexIndex, tf.toNormalized(change.position.x, change.position.y))
                    }
                },
            )
        }
    } else {
        Modifier
    }

    val emeraldArgb = remember { VisionEmerald.toArgb() }
    val blueArgb = remember { VisionBlue.toArgb() }

    Canvas(modifier = modifier.fillMaxSize().then(dragModifier)) {
        val overlay = liveOverlayState.value
        val srcW = (if (isFillCenter) overlay.liveFrameWidth else staticSourceWidth).coerceAtLeast(1)
        val srcH = (if (isFillCenter) overlay.liveFrameHeight else staticSourceHeight).coerceAtLeast(1)

        val tf = computeViewportTransform(
            canvasWidth = size.width,
            canvasHeight = size.height,
            imageWidth = srcW,
            imageHeight = srcH,
            isFillCenter = isFillCenter,
        )

        val canvas = drawContext.canvas.nativeCanvas
        drawNativeViewfinderReticles(canvas, size.width, size.height, paints)

        if (showZoneAndLine || taskMode == VisionTaskMode.LINE_CROSSING) {
            drawNativePolygonZone(canvas, size.width, size.height, tf, zoneConfig, overlay.analytics, paints)
            drawNativeCrossingLine(canvas, size.width, tf, lineConfig, overlay.analytics, paints)
        }

        val detections = overlay.detections
        for (i in detections.indices) {
            val det = detections[i]
            val baseColorArgb = when {
                det.isEnrolledFace -> emeraldArgb
                det.trackId != null -> blueArgb
                else -> BOX_PALETTE_ARGB[det.classId.mod(BOX_PALETTE_ARGB.size)]
            }

            if (showTrajectories && det.trajectory.size >= 2) {
                drawNativeTrajectoryPath(canvas, tf, det.trajectory, baseColorArgb, paints)
            }

            val left = tf.screenX(det.box.left)
            val top = tf.screenY(det.box.top)
            val right = max(left + 12f, tf.screenX(det.box.right))
            val bottom = max(top + 12f, tf.screenY(det.box.bottom))

            if (taskMode == VisionTaskMode.FACE_RECOGNITION) {
                drawNativeCornerBrackets(canvas, left, top, right, bottom, baseColorArgb, paints)
            } else {
                paints.boxFillPaint.color = withAlpha(baseColorArgb, 26)
                canvas.drawRect(left, top, right, bottom, paints.boxFillPaint)
                paints.boxStrokePaint.color = baseColorArgb
                canvas.drawRect(left, top, right, bottom, paints.boxStrokePaint)
            }

            if (det.keypoints.isNotEmpty()) {
                drawNativePoseKeypoints(canvas, tf, det, paints)
            }

            drawNativeDetectionLabelBadge(
                canvas = canvas,
                canvasWidth = size.width,
                boxLeft = left,
                boxTop = top,
                det = det,
                badgeColorArgb = baseColorArgb,
                paints = paints,
            )
        }
    }
}

private fun withAlpha(argb: Int, alpha: Int): Int =
    (argb and 0x00FFFFFF) or ((alpha and 0xFF) shl 24)

private fun drawNativeViewfinderReticles(
    canvas: android.graphics.Canvas,
    width: Float,
    height: Float,
    p: OverlayNativePaints,
) {
    val mx = p.reticleMarginX
    val mt = p.reticleMarginTop
    val len = p.reticleCornerLen
    val by = (height - p.reticleMarginBottom).coerceAtLeast(mt + 80f)
    val paint = p.reticleStrokePaint
    paint.alpha = 115

    // Top-left & Top-right
    canvas.drawLine(mx, mt, mx + len, mt, paint)
    canvas.drawLine(mx, mt, mx, mt + len, paint)
    canvas.drawLine(width - mx, mt, width - mx - len, mt, paint)
    canvas.drawLine(width - mx, mt, width - mx, mt + len, paint)
    // Bottom-left & Bottom-right
    canvas.drawLine(mx, by, mx + len, by, paint)
    canvas.drawLine(mx, by, mx, by - len, paint)
    canvas.drawLine(width - mx, by, width - mx - len, by, paint)
    canvas.drawLine(width - mx, by, width - mx, by - len, paint)

    val cx = width * 0.5f
    val cy = height * 0.48f
    paint.alpha = 76
    canvas.drawCircle(cx, cy, p.reticleRadius, paint)
    canvas.drawCircle(cx, cy, p.reticleDotRadius, p.reticleDotPaint)
}

private fun drawNativeCornerBrackets(
    canvas: android.graphics.Canvas,
    x1: Float,
    y1: Float,
    x2: Float,
    y2: Float,
    colorArgb: Int,
    p: OverlayNativePaints,
) {
    val w = x2 - x1
    val h = y2 - y1
    val len = min(w, h) * 0.22f
    p.boxFillPaint.color = withAlpha(colorArgb, 20)
    canvas.drawRect(x1, y1, x2, y2, p.boxFillPaint)

    val bp = p.bracketStrokePaint
    bp.color = colorArgb
    canvas.drawLine(x1, y1, x1 + len, y1, bp)
    canvas.drawLine(x1, y1, x1, y1 + len, bp)
    canvas.drawLine(x2, y1, x2 - len, y1, bp)
    canvas.drawLine(x2, y1, x2, y1 + len, bp)
    canvas.drawLine(x1, y2, x1 + len, y2, bp)
    canvas.drawLine(x1, y2, x1, y2 - len, bp)
    canvas.drawLine(x2, y2, x2 - len, y2, bp)
    canvas.drawLine(x2, y2, x2, y2 - len, bp)
}

private fun drawNativeTrajectoryPath(
    canvas: android.graphics.Canvas,
    tf: ViewportTransform,
    trajectory: List<NormalizedPoint>,
    colorArgb: Int,
    p: OverlayNativePaints,
) {
    val path = p.reusablePath
    path.rewind()
    var lastX = 0f
    var lastY = 0f
    for (idx in trajectory.indices) {
        val pt = trajectory[idx]
        val sx = tf.screenX(pt.x)
        val sy = tf.screenY(pt.y)
        if (idx == 0) path.moveTo(sx, sy) else path.lineTo(sx, sy)
        lastX = sx
        lastY = sy
    }
    p.trajStrokePaint.color = withAlpha(colorArgb, 217)
    canvas.drawPath(path, p.trajStrokePaint)

    p.solidFillPaint.color = colorArgb
    canvas.drawCircle(lastX, lastY, p.trajDotRadius, p.solidFillPaint)
}

private fun drawNativePoseKeypoints(
    canvas: android.graphics.Canvas,
    tf: ViewportTransform,
    det: DetectionResult,
    p: OverlayNativePaints,
) {
    val kps = det.keypoints
    val size = kps.size
    for (pair in COCO_SKELETON) {
        val a = pair[0]
        val b = pair[1]
        if (a < size && b < size) {
            val ka = kps[a]
            val kb = kps[b]
            if (ka.confidence > 0.3f && kb.confidence > 0.3f) {
                canvas.drawLine(
                    tf.screenX(ka.x),
                    tf.screenY(ka.y),
                    tf.screenX(kb.x),
                    tf.screenY(kb.y),
                    p.kpLinePaint,
                )
            }
        }
    }
    for (i in 0 until size) {
        val kp = kps[i]
        if (kp.confidence > 0.3f) {
            canvas.drawCircle(tf.screenX(kp.x), tf.screenY(kp.y), p.keypointRadius, p.kpDotPaint)
        }
    }
}

private fun drawNativeDetectionLabelBadge(
    canvas: android.graphics.Canvas,
    canvasWidth: Float,
    boxLeft: Float,
    boxTop: Float,
    det: DetectionResult,
    badgeColorArgb: Int,
    p: OverlayNativePaints,
) {
    val titleText = when {
        det.matchedFaceName != null -> {
            val pct = ((det.matchedFaceScore ?: det.confidence) * 100).toInt()
            "Matched: ${det.matchedFaceName} ($pct%)"
        }
        det.trackId != null -> {
            val name = det.label.replaceFirstChar { it.uppercase() }
            String.format(Locale.US, "ID %d • %s [%.2f]", det.trackId, name, det.confidence)
        }
        else -> {
            String.format(Locale.US, "%s [%.2f]", det.label, det.confidence)
        }
    }

    val tp = p.badgeTextPaint
    val fm = tp.fontMetrics
    val textW = tp.measureText(titleText)
    val textH = fm.descent - fm.ascent
    val badgeW = textW + p.padH * 2f
    val badgeH = textH + p.padV * 2f
    val bx = boxLeft.coerceIn(4f, (canvasWidth - badgeW - 4f).coerceAtLeast(4f))
    val by = (boxTop - badgeH - 2f).coerceAtLeast(4f)

    p.solidFillPaint.color = badgeColorArgb
    p.reusableRect.set(bx, by, bx + badgeW, by + badgeH)
    canvas.drawRoundRect(p.reusableRect, p.badgeRadius, p.badgeRadius, p.solidFillPaint)
    canvas.drawText(titleText, bx + p.padH, by + p.padV - fm.ascent, tp)

    if (det.isEnrolledFace) {
        val ep = p.enrolledTextPaint
        val efm = ep.fontMetrics
        val ew = ep.measureText("ENROLLED") + p.padH * 1.5f
        val eh = (efm.descent - efm.ascent) + p.enrolledChipPadV * 2f
        val ey = by + badgeH + 3f * p.px1
        p.solidFillPaint.color = 0xBA1E3A34.toInt()
        p.reusableRect.set(bx, ey, bx + ew, ey + eh)
        val r = 4f * p.px1
        canvas.drawRoundRect(p.reusableRect, r, r, p.solidFillPaint)
        canvas.drawText("ENROLLED", bx + p.padH * 0.75f, ey + p.enrolledChipPadV - efm.ascent, ep)
    }
}

private fun drawNativeCrossingLine(
    canvas: android.graphics.Canvas,
    canvasWidth: Float,
    tf: ViewportTransform,
    lineConfig: LineCrossingConfig,
    analytics: AnalyticsSnapshot,
    p: OverlayNativePaints,
) {
    val x1 = tf.screenX(lineConfig.start.x)
    val y1 = tf.screenY(lineConfig.start.y)
    val x2 = tf.screenX(lineConfig.end.x)
    val y2 = tf.screenY(lineConfig.end.y)
    val midX = (x1 + x2) * 0.5f
    val midY = (y1 + y2) * 0.5f

    canvas.drawLine(x1, y1, x2, y2, p.lineGlowPaint)
    canvas.drawLine(x1, y1, x2, y2, p.lineCorePaint)
    p.solidFillPaint.color = p.lineCorePaint.color
    canvas.drawCircle(x1, y1, p.lineDotRadius, p.solidFillPaint)
    canvas.drawCircle(x2, y2, p.lineDotRadius, p.solidFillPaint)

    val angle = atan2((y2 - y1).toDouble(), (x2 - x1).toDouble())
    val perpAngle = angle - Math.PI / 2.0
    val dx = (cos(perpAngle) * p.arrowLen).toFloat()
    val dy = (sin(perpAngle) * p.arrowLen).toFloat()
    canvas.drawLine(midX - dx, midY - dy, midX + dx, midY + dy, p.lineArrowPaint)

    val label = "↑ IN: ${analytics.lineCrossIn} | ↓ OUT: ${analytics.lineCrossOut}"
    val lp = p.lineLabelPaint
    val fm = lp.fontMetrics
    val pillW = lp.measureText(label) + p.pillPadH * 2f
    val pillH = (fm.descent - fm.ascent) + p.pillPadV * 2f
    val px = (midX - pillW * 0.5f).coerceIn(8f, (canvasWidth - pillW - 8f).coerceAtLeast(8f))
    val py = (midY - p.arrowLen - pillH - 8f * p.px1).coerceAtLeast(8f)

    p.solidFillPaint.color = 0xA8475569.toInt()
    p.reusableRect.set(px, py, px + pillW, py + pillH)
    canvas.drawRoundRect(p.reusableRect, p.pillRadius, p.pillRadius, p.solidFillPaint)

    p.pillStrokePaint.color = withAlpha(p.lineCorePaint.color, 153)
    canvas.drawRoundRect(p.reusableRect, p.pillRadius, p.pillRadius, p.pillStrokePaint)
    canvas.drawText(label, px + p.pillPadH, py + p.pillPadV - fm.ascent, lp)
}

private fun drawNativePolygonZone(
    canvas: android.graphics.Canvas,
    canvasWidth: Float,
    canvasHeight: Float,
    tf: ViewportTransform,
    zoneConfig: ZonePolygonConfig,
    analytics: AnalyticsSnapshot,
    p: OverlayNativePaints,
) {
    val verts = zoneConfig.vertices
    if (verts.size < 3) return

    val path = p.reusablePath
    path.rewind()
    var sumX = 0f
    var sumY = 0f
    var maxY = Float.NEGATIVE_INFINITY

    for (i in verts.indices) {
        val sx = tf.screenX(verts[i].x)
        val sy = tf.screenY(verts[i].y)
        if (i == 0) path.moveTo(sx, sy) else path.lineTo(sx, sy)
        sumX += sx
        sumY += sy
        if (sy > maxY) maxY = sy
    }
    path.close()

    canvas.drawPath(path, p.zoneFillPaint)
    canvas.drawPath(path, p.zoneDashPaint)

    for (i in verts.indices) {
        val sx = tf.screenX(verts[i].x)
        val sy = tf.screenY(verts[i].y)
        p.solidFillPaint.color = 0xFF334155.toInt()
        canvas.drawCircle(sx, sy, p.vertexOuterRadius, p.solidFillPaint)
        p.solidFillPaint.color = p.zoneDashPaint.color
        canvas.drawCircle(sx, sy, p.vertexInnerRadius, p.solidFillPaint)
    }

    val cx = sumX / verts.size.toFloat()
    val cy = sumY / verts.size.toFloat()
    val ztp = p.zoneTitlePaint
    val zfm = ztp.fontMetrics
    val lineH = zfm.descent - zfm.ascent
    canvas.drawText(zoneConfig.name, cx, cy - lineH * 0.25f, ztp)
    canvas.drawText("(${zoneConfig.subtitle})", cx, cy + lineH * 0.85f, ztp)

    val statusText = "Zone A: ${analytics.zoneOccupancy} inside • Dwell Avg: ${analytics.zoneDwellAvgSec}s"
    val zsp = p.zoneStatusPaint
    val sfm = zsp.fontMetrics
    val pillW = zsp.measureText(statusText) + p.pillPadH * 2f
    val pillH = (sfm.descent - sfm.ascent) + p.pillPadV * 2f
    val px = (cx - pillW * 0.5f).coerceIn(8f, (canvasWidth - pillW - 8f).coerceAtLeast(8f))
    val py = (maxY + 8f * p.px1).coerceAtMost(canvasHeight - pillH - 8f * p.px1)

    p.solidFillPaint.color = 0xA8475569.toInt()
    p.reusableRect.set(px, py, px + pillW, py + pillH)
    canvas.drawRoundRect(p.reusableRect, p.pillRadius, p.pillRadius, p.solidFillPaint)

    p.pillStrokePaint.color = withAlpha(p.zoneDashPaint.color, 166)
    canvas.drawRoundRect(p.reusableRect, p.pillRadius, p.pillRadius, p.pillStrokePaint)
    canvas.drawText(statusText, px + p.pillPadH, py + p.pillPadV - sfm.ascent, zsp)
}
