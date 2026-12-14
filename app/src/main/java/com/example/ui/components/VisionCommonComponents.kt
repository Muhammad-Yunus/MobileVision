package com.example.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Analytics
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.model.InputSourceMode
import com.example.ui.theme.MonoMetricStyle
import com.example.ui.theme.VisionBackground
import com.example.ui.theme.VisionBackgroundCenter
import com.example.ui.theme.VisionCoral
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionGlassShadow
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary

enum class VisionTab(
    val label: String,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector,
    val testTag: String,
) {
    HOME("Home", Icons.Rounded.Home, Icons.Outlined.Home, "tab_home"),
    MODELS("Models", Icons.Rounded.Layers, Icons.Outlined.Layers, "tab_models"),
    CAMERA("Camera", Icons.Rounded.CameraAlt, Icons.Outlined.CameraAlt, "tab_camera"),
    ANALYTICS("Analytics", Icons.Rounded.Analytics, Icons.Outlined.Analytics, "tab_analytics"),
    SETTINGS("Settings", Icons.Rounded.Settings, Icons.Outlined.Settings, "tab_settings"),
}

/**
 * Misty slate frosted glass container inspired by the reference workflow canvas:
 * translucent frosted fill + crisp 1dp glass rim + subtle shadow.
 */
@Composable
fun IosGlassSurface(
    modifier: Modifier = Modifier,
    shape: Shape = RoundedCornerShape(18.dp),
    baseAlpha: Float = 0.16f,
    tintColor: Color? = null,
    accentBorderColor: Color? = null,
    overCamera: Boolean = false,
    elevation: Dp = 8.dp,
    content: @Composable BoxScope.() -> Unit,
) {
    val fillColor = if (overCamera) {
        (tintColor ?: Color(0xFF475569)).copy(alpha = baseAlpha.coerceAtLeast(0.56f))
    } else {
        (tintColor ?: Color.White).copy(alpha = baseAlpha)
    }

    val borderColor = accentBorderColor?.copy(alpha = 0.90f)
        ?: Color.White.copy(alpha = if (overCamera) 0.44f else 0.36f)

    Box(
        modifier = modifier
            .shadow(
                elevation = elevation,
                shape = shape,
                ambientColor = VisionGlassShadow,
                spotColor = VisionGlassShadow,
            )
            .clip(shape)
            .background(fillColor)
            .border(width = 1.dp, color = borderColor, shape = shape),
        content = content,
    )
}

/**
 * Misty cool-slate atmospheric canvas with subtle warm center depth and crisp micro dot-grid
 * matching the reference frosted glass workspace aesthetic.
 */
@Composable
fun VisionScreenBackdrop(
    modifier: Modifier = Modifier,
    content: @Composable BoxScope.() -> Unit,
) {
    Box(
        modifier = modifier
            .fillMaxSize()
            .background(VisionBackground),
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height

            // Soft atmospheric slate-taupe center wash
            drawRect(
                brush = Brush.radialGradient(
                    colors = listOf(
                        VisionBackgroundCenter.copy(alpha = 0.72f),
                        VisionBackground.copy(alpha = 0.92f),
                    ),
                    center = Offset(w * 0.5f, h * 0.44f),
                    radius = maxOf(w, h) * 0.72f,
                ),
            )

            // Crisp micro dot-grid across canvas
            val stepPx = 18.dp.toPx()
            val dotRadius = 0.9.dp.toPx()
            val dotColor = Color.White.copy(alpha = 0.13f)
            var y = stepPx * 0.5f
            while (y < h) {
                var x = stepPx * 0.5f
                while (x < w) {
                    drawCircle(
                        color = dotColor,
                        radius = dotRadius,
                        center = Offset(x, y),
                    )
                    x += stepPx
                }
                y += stepPx
            }
        }
        content()
    }
}

@Composable
fun VisionBottomNavBar(
    selectedTab: VisionTab,
    onSelectTab: (VisionTab) -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 12.dp, vertical = 10.dp),
        contentAlignment = Alignment.Center,
    ) {
        IosGlassSurface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(26.dp),
            baseAlpha = 0.60f,
            tintColor = Color(0xFF475569),
            overCamera = true,
            elevation = 12.dp,
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 5.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.SpaceEvenly,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                VisionTab.entries.forEach { tab ->
                    val isSelected = tab == selectedTab
                    val tint = if (isSelected) VisionTextPrimary else VisionTextSecondary.copy(alpha = 0.85f)

                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(20.dp))
                            .then(
                                if (isSelected) {
                                    Modifier
                                        .background(Color.White.copy(alpha = 0.24f))
                                        .border(
                                            width = 1.dp,
                                            color = Color.White.copy(alpha = 0.52f),
                                            shape = RoundedCornerShape(20.dp),
                                        )
                                } else {
                                    Modifier
                                }
                            )
                            .clickable { onSelectTab(tab) }
                            .padding(vertical = 8.dp, horizontal = 2.dp)
                            .testTag(tab.testTag),
                        contentAlignment = Alignment.Center,
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.Center,
                        ) {
                            Icon(
                                imageVector = if (isSelected) tab.selectedIcon else tab.unselectedIcon,
                                contentDescription = tab.label,
                                tint = tint,
                                modifier = Modifier.size(20.dp),
                            )
                            Spacer(modifier = Modifier.height(2.dp))
                            Text(
                                text = tab.label,
                                style = MaterialTheme.typography.labelSmall.copy(
                                    fontSize = 10.5.sp,
                                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium,
                                ),
                                color = tint,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun FloatingVisionHeaderCard(
    title: String,
    modelFileName: String?,
    fps: Int,
    latencyMs: Float?,
    inputSourceMode: InputSourceMode,
    runtimeBadge: String? = null,
    modifier: Modifier = Modifier,
) {
    IosGlassSurface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        baseAlpha = 0.58f,
        overCamera = true,
        elevation = 10.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.Center,
            ) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = VisionTextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(modifier = Modifier.width(8.dp))
                val isLive = inputSourceMode == InputSourceMode.LIVE_CAMERA
                val badgeColor = if (isLive) VisionCoral else VisionCyan
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(badgeColor),
                )
                Spacer(modifier = Modifier.width(5.dp))
                Text(
                    text = if (isLive) "LIVE" else "STATIC",
                    style = MaterialTheme.typography.labelMedium.copy(
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 0.8.sp,
                    ),
                    color = badgeColor,
                )
                if (!runtimeBadge.isNullOrBlank()) {
                    Spacer(modifier = Modifier.width(6.dp))
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .background(VisionCyan.copy(alpha = 0.20f))
                            .padding(horizontal = 6.dp, vertical = 2.dp),
                    ) {
                        Text(
                            text = runtimeBadge,
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                            color = VisionCyan,
                        )
                    }
                }
            }
            Spacer(modifier = Modifier.height(3.dp))
            val modelDisplay = modelFileName ?: "No Model Loaded"
            val metricText = if (latencyMs != null && latencyMs > 0f) {
                "Model: $modelDisplay • $fps FPS | ${"%.1f".format(latencyMs)}ms"
            } else {
                "Model: $modelDisplay • $fps FPS"
            }
            Text(
                text = metricText,
                style = MonoMetricStyle,
                color = VisionTextSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
fun StatusPillBadge(
    text: String,
    isPositive: Boolean,
    modifier: Modifier = Modifier,
) {
    val bg = if (isPositive) {
        VisionEmerald.copy(alpha = 0.18f)
    } else {
        VisionCoral.copy(alpha = 0.18f)
    }
    val border = if (isPositive) {
        VisionEmerald.copy(alpha = 0.65f)
    } else {
        VisionCoral.copy(alpha = 0.65f)
    }
    val fg = if (isPositive) Color(0xFFA7F3D0) else Color(0xFFFECDD3)

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(9.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(9.dp)),
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
            color = fg,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
        )
    }
}

@Composable
fun SectionOverline(
    text: String,
    modifier: Modifier = Modifier,
) {
    Text(
        text = text,
        style = MaterialTheme.typography.labelMedium.copy(
            fontWeight = FontWeight.SemiBold,
            letterSpacing = 0.9.sp,
        ),
        color = VisionTextMuted,
        modifier = modifier,
    )
}
