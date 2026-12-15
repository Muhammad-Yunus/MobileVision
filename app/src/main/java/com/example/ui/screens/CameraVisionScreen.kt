package com.example.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Close
import com.example.ui.theme.VisionIcons
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil.compose.AsyncImage
import com.example.camera.CameraPreviewViewport
import com.example.model.FaceEnrollment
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
import com.example.ui.theme.MonoMetricStyle
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBorderBright
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionSurface
import com.example.ui.theme.VisionSurfaceElevated
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary
import java.io.File
import kotlinx.coroutines.flow.StateFlow

@Composable
fun CameraVisionScreen(
    state: VisionUiState,
    overlayState: StateFlow<VisionOverlayState>,
    onCameraImage: (ImageProxy, Boolean) -> Unit,
    onCameraError: (String) -> Unit,
    onConfidenceChange: (Float) -> Unit,
    onTaskModeChange: (VisionTaskMode) -> Unit,
    onSwitchToLiveCamera: () -> Unit,
    onPickStaticImage: (Uri) -> Unit,
    onToggleFaceGallery: (Boolean?) -> Unit,
    onEnrollFaceFromCurrent: (String) -> Unit,
    onEnrollFaceFromUri: (String, Uri) -> Unit,
    onRemoveFace: (String) -> Unit,
    onDragZoneVertex: (Int, NormalizedPoint) -> Unit,
    onDragLineEndpoint: (Int, NormalizedPoint) -> Unit,
    onToggleLineZoneSheet: (Boolean?) -> Unit,
    onSelectCountingPreset: (Boolean, Boolean) -> Unit,
    onLineEnabledChange: (Boolean) -> Unit,
    onZoneEnabledChange: (Boolean) -> Unit,
    onLineDirectionChange: (LineDirectionMode) -> Unit,
    onToggleLineFlip: () -> Unit,
    onZoneDirectionChange: (ZoneDirectionMode) -> Unit,
    onResetLineZoneGeometry: () -> Unit,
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

    val staticGalleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(onPickStaticImage)
    }

    var showEnrollDialog by remember { mutableStateOf(false) }

    VisionScreenBackdrop(modifier = modifier.fillMaxSize()) {
        Box(modifier = Modifier.fillMaxSize()) {
            // 1. Live CameraX or Static Gallery Image Viewport (Full-bleed behind floating glass HUD)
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
                        CameraPermissionPrompt(
                            onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                            onPickStaticImage = {
                                staticGalleryLauncher.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            },
                            modifier = Modifier.align(Alignment.Center),
                        )
                    }
                }

                InputSourceMode.STATIC_IMAGE -> {
                    val bmp = state.staticBitmap
                    if (bmp != null) {
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "Static inference image",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize(),
                        )
                    } else {
                        Text(
                            text = "No image selected",
                            style = MaterialTheme.typography.bodyLarge,
                            color = VisionTextSecondary,
                            modifier = Modifier.align(Alignment.Center),
                        )
                    }
                }
            }

            // 2. Hardware-accelerated Draw-phase Computer Vision Canvas Overlay
            val showLineOrZoneOverlay = state.activeTaskMode == VisionTaskMode.LINE_CROSSING ||
                state.cameraLineZoneOverlayEnabled
            VisionOverlayCanvas(
                overlayStateFlow = overlayState,
                staticSourceWidth = state.staticImageWidth.coerceAtLeast(1),
                staticSourceHeight = state.staticImageHeight.coerceAtLeast(1),
                isFillCenter = state.inputSourceMode == InputSourceMode.LIVE_CAMERA,
                taskMode = state.activeTaskMode,
                showTrajectories = state.settings.showTrajectories,
                showZoneAndLine = showLineOrZoneOverlay,
                lineConfig = state.lineConfig,
                zoneConfig = state.zoneConfig,
                onDragZoneVertex = onDragZoneVertex,
                onDragLineEndpoint = onDragLineEndpoint,
                modifier = Modifier.fillMaxSize(),
            )

            // 3. Top Floating Frosted-Glass Header + Tracking/Source Pills
            Column(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                LiveCameraHeaderCard(
                    title = state.activeTaskMode.title,
                    modelFileName = state.activeModel?.fileName,
                    runtimeBadge = state.activeModel?.runtimeType?.badge,
                    inputSourceMode = state.inputSourceMode,
                    overlayState = overlayState,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    IosGlassSurface(
                        shape = RoundedCornerShape(12.dp),
                        baseAlpha = 0.56f,
                        overCamera = true,
                        elevation = 8.dp,
                        modifier = Modifier
                            .clip(RoundedCornerShape(12.dp))
                            .clickable {
                                if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                                    onSwitchToLiveCamera()
                                } else {
                                    staticGalleryLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                }
                            }
                            .testTag("chip_toggle_input_source"),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(
                                imageVector = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                                    VisionIcons.CameraAlt
                                } else {
                                    VisionIcons.PhotoLibrary
                                },
                                contentDescription = null,
                                tint = VisionCyan,
                                modifier = Modifier.size(15.dp),
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = if (state.inputSourceMode == InputSourceMode.STATIC_IMAGE) {
                                    "Switch to Live"
                                } else {
                                    "Load Photo"
                                },
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = VisionTextPrimary,
                            )
                        }
                    }

                    val lineZoneActive = showLineOrZoneOverlay &&
                        (state.lineConfig.enabled || state.zoneConfig.enabled)
                    val lineZoneBadge = when {
                        !lineZoneActive -> "Line & Zone"
                        state.lineConfig.enabled && state.zoneConfig.enabled -> "Line & Zone"
                        state.lineConfig.enabled -> "Line Only"
                        else -> "Zone Only"
                    }
                    IosGlassSurface(
                        shape = RoundedCornerShape(12.dp),
                        baseAlpha = if (state.showCameraLineZoneSheet || lineZoneActive) 0.68f else 0.56f,
                        tintColor = if (state.showCameraLineZoneSheet) Color(0xFF365370) else null,
                        accentBorderColor = when {
                            state.showCameraLineZoneSheet -> VisionCyan
                            lineZoneActive && !state.lineConfig.enabled -> VisionAmber
                            lineZoneActive -> VisionCyan
                            else -> null
                        },
                        overCamera = true,
                        elevation = 8.dp,
                        modifier = Modifier
                            .clip(RoundedCornerShape(12.dp))
                            .clickable { onToggleLineZoneSheet(null) }
                            .testTag("chip_toggle_line_zone_sheet"),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(
                                imageVector = VisionIcons.ShowChart,
                                contentDescription = "Configure line and zone",
                                tint = if (lineZoneActive && !state.lineConfig.enabled) VisionAmber else VisionCyan,
                                modifier = Modifier.size(15.dp),
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = lineZoneBadge,
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = VisionTextPrimary,
                            )
                        }
                    }
                }

                if (state.activeTaskMode == VisionTaskMode.FACE_RECOGNITION ||
                    state.activeTaskMode == VisionTaskMode.TRACKING ||
                    showLineOrZoneOverlay
                ) {
                    LiveTrackingPill(
                        overlayState = overlayState,
                        lineConfig = state.lineConfig,
                        zoneConfig = state.zoneConfig,
                        showLineZoneStats = showLineOrZoneOverlay,
                        modifier = Modifier.align(Alignment.End),
                    )
                }

                LiveTopClassificationBanner(
                    overlayState = overlayState,
                    modifier = Modifier.align(Alignment.CenterHorizontally),
                )
            }

            // 4. Bottom Frosted-Glass Controls Stack positioned cleanly above floating glass bottom nav bar
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(start = 14.dp, end = 14.dp, bottom = 92.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                AnimatedVisibility(visible = state.showCameraLineZoneSheet) {
                    LineZoneControlCard(
                        lineConfig = state.lineConfig,
                        zoneConfig = state.zoneConfig,
                        onSelectPreset = onSelectCountingPreset,
                        onLineEnabledChange = onLineEnabledChange,
                        onZoneEnabledChange = onZoneEnabledChange,
                        onLineDirectionChange = onLineDirectionChange,
                        onToggleLineFlip = onToggleLineFlip,
                        onZoneDirectionChange = onZoneDirectionChange,
                        onResetGeometry = onResetLineZoneGeometry,
                        onClose = { onToggleLineZoneSheet(false) },
                    )
                }

                AnimatedVisibility(
                    visible = state.activeTaskMode == VisionTaskMode.FACE_RECOGNITION && state.showFaceGallerySheet,
                ) {
                    FaceGalleryEnrollmentCard(
                        enrolledFaces = state.enrolledFaces,
                        onAddNew = { showEnrollDialog = true },
                        onRemoveFace = onRemoveFace,
                        onClose = { onToggleFaceGallery(false) },
                    )
                }

                // Metrics + Confidence Slider Glass Dock
                IosGlassSurface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(18.dp),
                    baseAlpha = 0.58f,
                    overCamera = true,
                    elevation = 12.dp,
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        LiveDetectionMetricsRow(
                            overlayState = overlayState,
                            acceleratorLabel = state.activeModel?.acceleratorLabel ?: state.settings.executionProvider.label,
                        )

                        val activeLabels = state.activeModel?.labels.orEmpty()
                        if (activeLabels.isNotEmpty() && activeLabels.size <= 5) {
                            Text(
                                text = "Model classes: ${activeLabels.joinToString(", ")}",
                                style = MaterialTheme.typography.labelSmall,
                                color = VisionCyan,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Conf: ${"%.2f".format(state.settings.confidenceThreshold)}",
                                style = MonoMetricStyle,
                                color = VisionCyan,
                                modifier = Modifier.width(84.dp),
                            )
                            Slider(
                                value = state.settings.confidenceThreshold,
                                onValueChange = onConfidenceChange,
                                valueRange = 0.15f..0.95f,
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("slider_confidence"),
                                colors = SliderDefaults.colors(
                                    thumbColor = Color.White,
                                    activeTrackColor = VisionSkyButton,
                                    inactiveTrackColor = Color.White.copy(alpha = 0.25f),
                                ),
                            )
                            if (state.activeTaskMode == VisionTaskMode.FACE_RECOGNITION) {
                                Spacer(modifier = Modifier.width(8.dp))
                                IosGlassSurface(
                                    shape = RoundedCornerShape(10.dp),
                                    baseAlpha = 0.65f,
                                    tintColor = VisionSkyButton,
                                    accentBorderColor = VisionCyan,
                                    overCamera = true,
                                    elevation = 4.dp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(10.dp))
                                        .clickable { onToggleFaceGallery(null) }
                                        .testTag("btn_toggle_face_gallery"),
                                ) {
                                    Text(
                                        text = "Faces (${state.enrolledFaces.size})",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = VisionTextPrimary,
                                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp),
                                    )
                                }
                            }
                        }
                    }
                }

                ModeSwitcherRow(
                    activeMode = state.activeTaskMode,
                    onSelectMode = { mode ->
                        onTaskModeChange(mode)
                        if (mode == VisionTaskMode.FACE_RECOGNITION) {
                            onToggleFaceGallery(true)
                        }
                    },
                )
            }
        }
    }

    if (showEnrollDialog) {
        FaceEnrollDialog(
            onDismiss = { showEnrollDialog = false },
            onEnrollCurrentFrame = { name ->
                onEnrollFaceFromCurrent(name)
                showEnrollDialog = false
            },
            onEnrollFromPhoto = { name, uri ->
                onEnrollFaceFromUri(name, uri)
                showEnrollDialog = false
            },
        )
    }
}

@Composable
private fun LiveCameraHeaderCard(
    title: String,
    modelFileName: String?,
    runtimeBadge: String?,
    inputSourceMode: InputSourceMode,
    overlayState: StateFlow<VisionOverlayState>,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    FloatingVisionHeaderCard(
        title = title,
        modelFileName = modelFileName,
        fps = overlay.fps,
        latencyMs = overlay.latencyMs,
        inputSourceMode = inputSourceMode,
        runtimeBadge = runtimeBadge,
    )
}

@Composable
private fun LiveTrackingPill(
    overlayState: StateFlow<VisionOverlayState>,
    lineConfig: LineCrossingConfig,
    zoneConfig: ZonePolygonConfig,
    showLineZoneStats: Boolean,
    modifier: Modifier = Modifier,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    val a = overlay.analytics
    val summaryText = buildString {
        append("Tracked: ${a.trackedCount}")
        if (showLineZoneStats && lineConfig.enabled) {
            append(" | Cross: ${a.totalLineCross}")
        }
        if (showLineZoneStats && zoneConfig.enabled) {
            append(" | Zone: ${a.zoneOccupancy}")
            if (zoneConfig.directionMode != ZoneDirectionMode.OCCUPANCY_ONLY) {
                append(" (${a.totalZoneEvents})")
            }
        }
    }
    IosGlassSurface(
        shape = RoundedCornerShape(12.dp),
        baseAlpha = 0.56f,
        overCamera = true,
        elevation = 8.dp,
        modifier = modifier,
    ) {
        Text(
            text = summaryText,
            style = MonoMetricStyle,
            color = VisionTextPrimary,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
        )
    }
}

@Composable
private fun LiveTopClassificationBanner(
    overlayState: StateFlow<VisionOverlayState>,
    modifier: Modifier = Modifier,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    overlay.topClassification?.let { cls ->
        IosGlassSurface(
            shape = RoundedCornerShape(12.dp),
            baseAlpha = 0.62f,
            overCamera = true,
            accentBorderColor = VisionEmerald,
            elevation = 8.dp,
            modifier = modifier,
        ) {
            Text(
                text = "Top Class: $cls",
                style = MonoMetricStyle,
                color = VisionEmerald,
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            )
        }
    }
}

@Composable
private fun LiveDetectionMetricsRow(
    overlayState: StateFlow<VisionOverlayState>,
    acceleratorLabel: String,
) {
    val overlay by overlayState.collectAsStateWithLifecycle()
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "FPS: ${overlay.fps} • ${"%.1f".format(overlay.latencyMs)}ms",
                style = MonoMetricStyle,
                color = VisionTextPrimary,
                maxLines = 1,
            )
            Text(
                text = "Detections: ${overlay.detectionCount}",
                style = MonoMetricStyle,
                color = if (overlay.detectionCount > 0) VisionEmerald else VisionTextSecondary,
                maxLines = 1,
            )
        }
        Text(
            text = "Prep ${"%.1f".format(overlay.preprocessMs)}ms • Infer ${"%.1f".format(overlay.inferMs)}ms • Dec ${"%.1f".format(overlay.decodeMs)}ms • $acceleratorLabel",
            style = MaterialTheme.typography.labelSmall,
            color = VisionCyan,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun FaceGalleryEnrollmentCard(
    enrolledFaces: List<FaceEnrollment>,
    onAddNew: () -> Unit,
    onRemoveFace: (String) -> Unit,
    onClose: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        baseAlpha = 0.62f,
        overCamera = true,
        elevation = 14.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Face Gallery Enrollment",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = VisionTextPrimary,
                )
                IconButton(
                    onClick = onClose,
                    modifier = Modifier.size(28.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Close,
                        contentDescription = "Close face gallery",
                        tint = VisionTextSecondary,
                        modifier = Modifier.size(18.dp),
                    )
                }
            }

            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(14.dp),
                contentPadding = PaddingValues(horizontal = 2.dp),
            ) {
                items(enrolledFaces, key = { it.id }) { face ->
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .clickable { onRemoveFace(face.id) }
                            .padding(4.dp),
                    ) {
                        AsyncImage(
                            model = File(face.thumbnailPath),
                            contentDescription = face.name,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .size(52.dp)
                                .clip(CircleShape)
                                .border(2.dp, VisionEmerald, CircleShape),
                        )
                        Spacer(modifier = Modifier.height(4.dp))
                        Text(
                            text = face.name,
                            style = MaterialTheme.typography.labelMedium,
                            color = VisionTextPrimary,
                            maxLines = 1,
                        )
                        Text(
                            text = "Verified",
                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
                            color = VisionEmerald,
                        )
                    }
                }

                item {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .clickable(onClick = onAddNew)
                            .padding(4.dp)
                            .testTag("btn_enroll_add_new"),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(52.dp)
                                .clip(CircleShape)
                                .background(VisionSurfaceElevated)
                                .border(1.dp, VisionBorderBright, CircleShape),
                            contentAlignment = Alignment.Center,
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Add,
                                contentDescription = "Add New Face",
                                tint = VisionTextPrimary,
                                modifier = Modifier.size(24.dp),
                            )
                        }
                        Spacer(modifier = Modifier.height(4.dp))
                        Text(
                            text = "Add New",
                            style = MaterialTheme.typography.labelMedium,
                            color = VisionTextSecondary,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ModeSwitcherRow(
    activeMode: VisionTaskMode,
    onSelectMode: (VisionTaskMode) -> Unit,
) {
    val items = listOf(
        VisionTaskMode.OBJECT_DETECTION to VisionIcons.CenterFocusStrong,
        VisionTaskMode.FACE_RECOGNITION to VisionIcons.Face,
        VisionTaskMode.TRACKING to VisionIcons.TrackChanges,
        VisionTaskMode.LINE_CROSSING to VisionIcons.ShowChart,
        VisionTaskMode.STATIC_COUNTING to VisionIcons.Tag,
        VisionTaskMode.POSE_ESTIMATION to VisionIcons.AccessibilityNew,
        VisionTaskMode.CLASSIFICATION to VisionIcons.Hub,
    )

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        items.forEach { (mode, icon) ->
            val selected = mode == activeMode
            ModeChipItem(
                label = mode.shortLabel,
                icon = icon,
                selected = selected,
                onClick = { onSelectMode(mode) },
                testTag = "mode_chip_${mode.name.lowercase()}",
            )
        }
    }
}

@Composable
private fun ModeChipItem(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    onClick: () -> Unit,
    testTag: String,
) {
    IosGlassSurface(
        modifier = Modifier
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .testTag(testTag),
        shape = RoundedCornerShape(16.dp),
        baseAlpha = if (selected) 0.68f else 0.56f,
        tintColor = if (selected) Color(0xFF476480) else null,
        accentBorderColor = if (selected) VisionCyan else null,
        overCamera = true,
        elevation = if (selected) 10.dp else 6.dp,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 13.dp, vertical = 9.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = if (selected) VisionCyan else VisionTextSecondary,
                modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.height(3.dp))
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium.copy(
                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                ),
                color = if (selected) VisionTextPrimary else VisionTextSecondary,
            )
        }
    }
}

@Composable
private fun CameraPermissionPrompt(
    onRequestPermission: () -> Unit,
    onPickStaticImage: () -> Unit,
    modifier: Modifier = Modifier,
) {
    IosGlassSurface(
        modifier = modifier.padding(24.dp),
        shape = RoundedCornerShape(20.dp),
        baseAlpha = 0.22f,
        elevation = 12.dp,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Icon(
                imageVector = VisionIcons.CameraAlt,
                contentDescription = null,
                tint = VisionCyan,
                modifier = Modifier.size(40.dp),
            )
            Text(
                text = "Camera Access Required",
                style = MaterialTheme.typography.titleLarge,
                color = VisionTextPrimary,
            )
            Text(
                text = "Grant Camera permission for real-time CameraX LiteRT / ONNX inference, or pick a photo from gallery for static analysis.",
                style = MaterialTheme.typography.bodyMedium,
                color = VisionTextSecondary,
            )
            Button(
                onClick = onRequestPermission,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("btn_grant_camera"),
                colors = ButtonDefaults.buttonColors(
                    containerColor = VisionSkyButton,
                    contentColor = Color.White,
                ),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Grant Camera Permission", fontWeight = FontWeight.SemiBold)
            }
            OutlinedButton(
                onClick = onPickStaticImage,
                modifier = Modifier.fillMaxWidth().height(46.dp),
                border = BorderStroke(1.dp, VisionBorderBright),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionTextPrimary),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Choose Image from Gallery")
            }
        }
    }
}

@Composable
private fun FaceEnrollDialog(
    onDismiss: () -> Unit,
    onEnrollCurrentFrame: (String) -> Unit,
    onEnrollFromPhoto: (String, Uri) -> Unit,
) {
    var name by remember { mutableStateOf("") }
    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) {
            onEnrollFromPhoto(name.ifBlank { "Subject" }, uri)
        }
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = VisionSurface,
        titleContentColor = VisionTextPrimary,
        textContentColor = VisionTextSecondary,
        title = { Text("Enroll Face to Local Gallery") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Enter a subject label and capture from the active frame or select a portrait photo.")
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Person Name") },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = VisionTextPrimary,
                        unfocusedTextColor = VisionTextPrimary,
                        focusedBorderColor = VisionCyan,
                        unfocusedBorderColor = VisionBorderBright,
                        focusedLabelColor = VisionCyan,
                        unfocusedLabelColor = VisionTextSecondary,
                        cursorColor = VisionCyan,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        },
        confirmButton = {
            Button(
                onClick = { onEnrollCurrentFrame(name.ifBlank { "Subject" }) },
                colors = ButtonDefaults.buttonColors(
                    containerColor = VisionSkyButton,
                    contentColor = Color.White,
                ),
            ) {
                Text("Capture Frame")
            }
        },
        dismissButton = {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                TextButton(
                    onClick = {
                        photoPicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                ) {
                    Text("From Photo", color = VisionCyan)
                }
                TextButton(onClick = onDismiss) {
                    Text("Cancel", color = VisionTextMuted)
                }
            }
        },
    )
}
