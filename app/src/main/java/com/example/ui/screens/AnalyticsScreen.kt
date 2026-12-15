package com.example.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.compose.animation.AnimatedVisibility
import com.example.camera.CameraPreviewViewport
import com.example.model.InputSourceMode
import com.example.model.LineCrossingConfig
import com.example.model.LineDirectionMode
import com.example.model.NormalizedPoint
import com.example.model.VisionOverlayState
import com.example.model.VisionTaskMode
import com.example.model.ZoneDirectionMode
import com.example.model.ZonePolygonConfig
import com.example.ui.VisionUiState
import com.example.ui.components.FloatingVisionHeaderCard
import com.example.ui.components.IosGlassSurface
import com.example.ui.components.LineZoneControlCard
import com.example.ui.components.VisionOverlayCanvas
import com.example.ui.components.VisionScreenBackdrop
import com.example.ui.theme.MonoBigCounterStyle
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBorderBright
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionIcons
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionSurfaceElevated
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary
import kotlinx.coroutines.flow.StateFlow

@Composable
fun AnalyticsScreen(
    state: VisionUiState,
    overlayState: StateFlow<VisionOverlayState>,
    onCameraImage: (ImageProxy, Boolean) -> Unit,
    onCameraError: (String) -> Unit,
    onDragZoneVertex: (Int, NormalizedPoint) -> Unit,
    onDragLineEndpoint: (Int, NormalizedPoint) -> Unit,
    onToggleLineZoneSheet: (Boolean?) -> Unit,
    onSelectCountingPreset: (Boolean, Boolean) -> Unit,
    onLineEnabledChange: (Boolean) -> Unit,
    onZoneEnabledChange: (Boolean) -> Unit,
    onLineDirectionChange: (LineDirectionMode) -> Unit,
    onToggleLineFlip: () -> Unit,
    onZoneDirectionChange: (ZoneDirectionMode) -> Unit,
    onResetAnalytics: () -> Unit,
    onPickStaticImage: (android.net.Uri) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasCameraPermission = granted
    }

    val galleryPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(onPickStaticImage)
    }

    VisionScreenBackdrop(modifier = modifier.fillMaxSize()) {
        Box(modifier = Modifier.fillMaxSize()) {
            when (state.inputSourceMode) {
                InputSourceMode.LIVE_CAMERA -> {
                    if (hasCameraPermission) {
                        CameraPreviewViewport(
                            useFrontCamera = state.settings.useFrontCamera,
                            targetWidth = state.settings.targetResolutionWidth,
                            targetHeight = state.settings.targetResolutionHeight,
                            onImageProxy = onCameraImage,
                            onCameraBindError = onCameraError,
                            modifier = Modifier.fillMaxSize(),
                        )
                    } else {
                        IosGlassSurface(
                            modifier = Modifier
                                .align(Alignment.Center)
                                .padding(24.dp),
                            shape = RoundedCornerShape(20.dp),
                            baseAlpha = 0.22f,
                            elevation = 12.dp,
                        ) {
                            Column(
                                modifier = Modifier.padding(20.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Text(
                                    text = "Grant Camera or Load Photo",
                                    style = MaterialTheme.typography.titleMedium,
                                    color = VisionTextPrimary,
                                )
                                Text(
                                    text = "Zone & line crossing analytics work on live CameraX frames or static gallery images.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = VisionTextSecondary,
                                )
                                Button(
                                    onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = VisionSkyButton,
                                        contentColor = Color.White,
                                    ),
                                    shape = RoundedCornerShape(12.dp),
                                ) {
                                    Text("Enable Camera")
                                }
                                Button(
                                    onClick = {
                                        galleryPicker.launch(
                                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                        )
                                    },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = Color.White.copy(alpha = 0.24f),
                                        contentColor = VisionTextPrimary,
                                    ),
                                    shape = RoundedCornerShape(12.dp),
                                ) {
                                    Text("Pick Static Photo")
                                }
                            }
                        }
                    }
                }

                InputSourceMode.STATIC_IMAGE -> {
                    state.staticBitmap?.let { bmp ->
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "Static analytics frame",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize(),
                        )
                    }
                }
            }

            VisionOverlayCanvas(
                overlayStateFlow = overlayState,
                staticSourceWidth = state.staticImageWidth.coerceAtLeast(1),
                staticSourceHeight = state.staticImageHeight.coerceAtLeast(1),
                isFillCenter = state.inputSourceMode == InputSourceMode.LIVE_CAMERA,
                taskMode = VisionTaskMode.LINE_CROSSING,
                showTrajectories = state.settings.showTrajectories,
                showZoneAndLine = true,
                lineConfig = state.lineConfig,
                zoneConfig = state.zoneConfig,
                onDragZoneVertex = onDragZoneVertex,
                onDragLineEndpoint = onDragLineEndpoint,
                modifier = Modifier.fillMaxSize(),
            )

            // Top Frosted-Glass Header + Static Count Inset Card
            Column(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                LiveAnalyticsHeaderCard(
                    title = "Counting & Zone Analysis",
                    modelFileName = state.activeModel?.fileName,
                    inputSourceMode = state.inputSourceMode,
                    overlayState = overlayState,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.Top,
                ) {
                    LiveStaticCountInsetCard(
                        overlayState = overlayState,
                        previewBitmap = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                            state.staticBitmap
                        } else {
                            state.liveThumbnailBitmap
                        },
                    )

                    Column(
                        horizontalAlignment = Alignment.End,
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        IosGlassSurface(
                            shape = RoundedCornerShape(12.dp),
                            baseAlpha = if (state.showAnalyticsLineZoneSheet) 0.68f else 0.56f,
                            tintColor = if (state.showAnalyticsLineZoneSheet) Color(0xFF365370) else null,
                            accentBorderColor = if (state.showAnalyticsLineZoneSheet) VisionCyan else null,
                            overCamera = true,
                            elevation = 8.dp,
                            modifier = Modifier
                                .clip(RoundedCornerShape(12.dp))
                                .clickable { onToggleLineZoneSheet(null) }
                                .testTag("btn_analytics_line_zone"),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    imageVector = VisionIcons.ShowChart,
                                    contentDescription = "Configure line and zone",
                                    tint = VisionCyan,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(modifier = Modifier.width(5.dp))
                                Text(
                                    text = "Line & Zone",
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = VisionTextPrimary,
                                )
                            }
                        }

                        IosGlassSurface(
                            shape = RoundedCornerShape(12.dp),
                            baseAlpha = 0.56f,
                            overCamera = true,
                            elevation = 8.dp,
                            modifier = Modifier
                                .clip(RoundedCornerShape(12.dp))
                                .clickable(onClick = onResetAnalytics)
                                .testTag("btn_reset_analytics"),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Refresh,
                                    contentDescription = "Reset counters",
                                    tint = VisionCyan,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(modifier = Modifier.width(5.dp))
                                Text(
                                    text = "Reset",
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = VisionTextPrimary,
                                )
                            }
                        }
                    }
                }
            }

            // Bottom Frosted-Glass Line/Zone Sheet + 3-column Metric Card positioned above floating glass bottom nav bar
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(start = 14.dp, end = 14.dp, bottom = 92.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                AnimatedVisibility(visible = state.showAnalyticsLineZoneSheet) {
                    LineZoneControlCard(
                        lineConfig = state.lineConfig,
                        zoneConfig = state.zoneConfig,
                        onSelectPreset = onSelectCountingPreset,
                        onLineEnabledChange = onLineEnabledChange,
                        onZoneEnabledChange = onZoneEnabledChange,
                        onLineDirectionChange = onLineDirectionChange,
                        onToggleLineFlip = onToggleLineFlip,
                        onZoneDirectionChange = onZoneDirectionChange,
                        onResetGeometry = onResetAnalytics,
                        onClose = { onToggleLineZoneSheet(false) },
                    )
                }

                IosGlassSurface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(18.dp),
                    baseAlpha = 0.58f,
                    overCamera = true,
                    elevation = 14.dp,
                ) {
                    LiveAnalyticsBottomCounters(
                        overlayState = overlayState,
                        lineConfig = state.lineConfig,
                        zoneConfig = state.zoneConfig,
                    )
                }
            }
        }
    }
}

@Composable
private fun LiveAnalyticsHeaderCard(
    title: String,
    modelFileName: String?,
    inputSourceMode: InputSourceMode,
    overlayState: StateFlow<VisionOverlayState>,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    FloatingVisionHeaderCard(
        title = title,
        modelFileName = modelFileName,
        fps = overlay.fps,
        latencyMs = null,
        inputSourceMode = inputSourceMode,
    )
}

@Composable
private fun LiveStaticCountInsetCard(
    overlayState: StateFlow<VisionOverlayState>,
    previewBitmap: Bitmap?,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    StaticCountInsetCard(
        label = overlay.analytics.staticCountLabel,
        count = overlay.analytics.staticCountValue,
        previewBitmap = previewBitmap,
    )
}

@Composable
private fun LiveAnalyticsBottomCounters(
    overlayState: StateFlow<VisionOverlayState>,
    lineConfig: LineCrossingConfig,
    zoneConfig: ZonePolygonConfig,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    val a = overlay.analytics
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceEvenly,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        val lineLabel = when {
            !lineConfig.enabled -> "Line (Off)"
            lineConfig.directionMode == LineDirectionMode.IN_ONLY -> "Line IN"
            lineConfig.directionMode == LineDirectionMode.OUT_ONLY -> "Line OUT"
            else -> "Line Cross"
        }
        val lineValue = if (lineConfig.enabled) a.totalLineCross.toString() else "--"
        val lineSub = when {
            !lineConfig.enabled -> "Disabled"
            lineConfig.directionMode == LineDirectionMode.BIDIRECTIONAL -> "IN ${a.lineCrossIn} • OUT ${a.lineCrossOut}"
            lineConfig.flipDirection -> "Flipped"
            else -> lineConfig.directionMode.shortLabel
        }
        AnalyticsMetricColumn(
            label = lineLabel,
            value = lineValue,
            sublabel = lineSub,
            accent = if (lineConfig.enabled) VisionCyan else VisionTextMuted,
            modifier = Modifier.weight(1f),
        )
        Box(
            modifier = Modifier
                .width(1.dp)
                .height(42.dp)
                .background(VisionBorderBright),
        )
        val zoneLabel = if (zoneConfig.enabled) "Zone Inside" else "Zone (Off)"
        val zoneValue = if (zoneConfig.enabled) a.zoneOccupancy.toString() else "--"
        val zoneSub = when {
            !zoneConfig.enabled -> "Disabled"
            zoneConfig.directionMode == ZoneDirectionMode.ENTER_AND_EXIT -> "+${a.zoneEnterCount} / -${a.zoneExitCount}"
            zoneConfig.directionMode == ZoneDirectionMode.ENTER_ONLY -> "Enter: ${a.zoneEnterCount}"
            zoneConfig.directionMode == ZoneDirectionMode.EXIT_ONLY -> "Exit: ${a.zoneExitCount}"
            else -> "Dwell ${a.zoneDwellAvgSec}s"
        }
        AnalyticsMetricColumn(
            label = zoneLabel,
            value = zoneValue,
            sublabel = zoneSub,
            accent = if (zoneConfig.enabled) VisionAmber else VisionTextMuted,
            modifier = Modifier.weight(1f),
        )
        Box(
            modifier = Modifier
                .width(1.dp)
                .height(42.dp)
                .background(VisionBorderBright),
        )
        val thirdLabel = if (zoneConfig.enabled && zoneConfig.directionMode != ZoneDirectionMode.OCCUPANCY_ONLY && !lineConfig.enabled) {
            "Zone Events"
        } else {
            "Total Counted"
        }
        val thirdValue = if (zoneConfig.enabled && zoneConfig.directionMode != ZoneDirectionMode.OCCUPANCY_ONLY && !lineConfig.enabled) {
            a.totalZoneEvents.toString()
        } else {
            a.totalCounted.toString()
        }
        val thirdSub = "Tracked: ${a.trackedCount}"
        AnalyticsMetricColumn(
            label = thirdLabel,
            value = thirdValue,
            sublabel = thirdSub,
            accent = VisionEmerald,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun StaticCountInsetCard(
    label: String,
    count: Int,
    previewBitmap: Bitmap?,
) {
    IosGlassSurface(
        shape = RoundedCornerShape(14.dp),
        baseAlpha = 0.56f,
        overCamera = true,
        elevation = 10.dp,
        modifier = Modifier.width(184.dp),
    ) {
        Column(
            modifier = Modifier.padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = "STATIC COUNT:",
                style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                color = VisionTextMuted,
            )
            Text(
                text = "$label ($count Items)",
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = VisionTextPrimary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(74.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(VisionSurfaceElevated),
                contentAlignment = Alignment.Center,
            ) {
                if (previewBitmap != null) {
                    Image(
                        bitmap = previewBitmap.asImageBitmap(),
                        contentDescription = "Static count preview",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                } else {
                    Text(
                        text = "Awaiting Frame",
                        style = MaterialTheme.typography.bodySmall,
                        color = VisionTextMuted,
                    )
                }
            }
        }
    }
}

@Composable
private fun AnalyticsMetricColumn(
    label: String,
    value: String,
    sublabel: String,
    accent: Color,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = VisionTextSecondary,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Spacer(modifier = Modifier.height(2.dp))
        Text(
            text = value,
            style = MonoBigCounterStyle,
            color = accent,
        )
        Text(
            text = sublabel,
            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
            color = VisionTextMuted,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
