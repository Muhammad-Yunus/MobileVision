package com.example.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.model.VisionOverlayState
import com.example.ui.VisionUiState
import com.example.ui.components.IosGlassSurface
import com.example.ui.components.SectionOverline
import com.example.ui.components.StatusPillBadge
import com.example.ui.components.VisionScreenBackdrop
import com.example.ui.theme.MonoMetricStyle
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBlue
import com.example.ui.theme.VisionBorder
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary
import com.example.ui.theme.VisionViolet
import kotlinx.coroutines.flow.StateFlow

@Composable
fun HomeScreen(
    state: VisionUiState,
    overlayState: StateFlow<VisionOverlayState>,
    onOpenModels: () -> Unit,
    onLaunchLiveCamera: () -> Unit,
    onPickStaticImage: (Uri) -> Unit,
    onOpenAnalytics: () -> Unit,
    onOpenFaceGallery: () -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val liveOverlay by overlayState.collectAsStateWithLifecycle()
    val galleryPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(onPickStaticImage)
    }

    val statusTop = WindowInsets.statusBars.asPaddingValues().calculateTopPadding()
    val navBottom = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()

    VisionScreenBackdrop(modifier = modifier.fillMaxSize()) {
        Box(
            modifier = Modifier.fillMaxSize(),
            contentAlignment = Alignment.TopCenter,
        ) {
            LazyColumn(
                modifier = Modifier
                    .widthIn(max = 620.dp)
                    .fillMaxSize(),
                contentPadding = PaddingValues(
                    start = 16.dp,
                    end = 16.dp,
                    top = statusTop + 12.dp,
                    bottom = navBottom + 116.dp,
                ),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // 1. Header Brand + Engine Status Pill
                item {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "Mobile Vision",
                                style = MaterialTheme.typography.headlineMedium,
                                color = VisionTextPrimary,
                            )
                            Spacer(modifier = Modifier.height(2.dp))
                            Text(
                                text = "On-Device Computer Vision Workspace",
                                style = MaterialTheme.typography.bodyMedium,
                                color = VisionTextSecondary,
                            )
                        }
                        StatusPillBadge(
                            text = if (state.activeModel != null) "Engine Ready" else "No Model",
                            isPositive = state.activeModel != null,
                        )
                    }
                }

                // 2. Frosted-Glass Mascot Hero Card
                item {
                    MascotHeroGlassCard(
                        state = state,
                        onPrimaryAction = {
                            if (state.activeModel != null) {
                                onLaunchLiveCamera()
                            } else {
                                onOpenModels()
                            }
                        },
                    )
                }

                // 3. Quick Access Workspace Menu Grid
                item {
                    SectionOverline(
                        text = "WORKSPACE MENU",
                        modifier = Modifier.padding(top = 4.dp),
                    )
                }

                item {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        HomeMenuGlassCard(
                            title = "Models & Swap",
                            subtitle = if (state.recentModels.isEmpty()) {
                                "Import .tflite / .onnx"
                            } else {
                                "${state.recentModels.size} local models ready"
                            },
                            badgeText = state.activeModel?.runtimeType?.badge ?: "DUAL",
                            icon = Icons.Rounded.Layers,
                            accentColor = VisionCyan,
                            testTag = "home_card_models",
                            onClick = onOpenModels,
                            modifier = Modifier.weight(1f),
                        )
                        HomeMenuGlassCard(
                            title = "Live Camera",
                            subtitle = "Real-time CameraX stream",
                            badgeText = "LIVE",
                            icon = Icons.Rounded.CameraAlt,
                            accentColor = VisionEmerald,
                            testTag = "home_card_camera",
                            onClick = onLaunchLiveCamera,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }

                item {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        HomeMenuGlassCard(
                            title = "Static Image",
                            subtitle = "Infer photo from gallery",
                            badgeText = "PHOTO",
                            icon = Icons.Rounded.PhotoLibrary,
                            accentColor = VisionBlue,
                            testTag = "home_card_static",
                            onClick = {
                                galleryPickerLauncher.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            },
                            modifier = Modifier.weight(1f),
                        )
                        HomeMenuGlassCard(
                            title = "Zone Analytics",
                            subtitle = "Crossing IN/OUT & dwell",
                            badgeText = "${liveOverlay.analytics.totalLineCross} Cross",
                            icon = Icons.Rounded.Analytics,
                            accentColor = VisionAmber,
                            testTag = "home_card_analytics",
                            onClick = onOpenAnalytics,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }

                item {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        HomeMenuGlassCard(
                            title = "Face Gallery",
                            subtitle = "Local identity matching",
                            badgeText = "${state.enrolledFaces.size} Faces",
                            icon = Icons.Rounded.Face,
                            accentColor = VisionViolet,
                            testTag = "home_card_faces",
                            onClick = onOpenFaceGallery,
                            modifier = Modifier.weight(1f),
                        )
                        HomeMenuGlassCard(
                            title = "Engine Settings",
                            subtitle = "${state.activeModel?.acceleratorLabel ?: state.settings.executionProvider.label} • ${state.settings.numThreads}T",
                            badgeText = "CONF ${"%.2f".format(state.settings.confidenceThreshold)}",
                            icon = Icons.Rounded.Settings,
                            accentColor = VisionTextSecondary,
                            testTag = "home_card_settings",
                            onClick = onOpenSettings,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }

                // 4. Active Runtime Telemetry Glass Summary
                item {
                    ActivePipelineSummaryCard(
                        state = state,
                        overlay = liveOverlay,
                        onOpenCamera = onLaunchLiveCamera,
                    )
                }
            }
        }
    }
}

@Composable
private fun MascotHeroGlassCard(
    state: VisionUiState,
    onPrimaryAction: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        baseAlpha = 0.18f,
        accentBorderColor = VisionCyan.copy(alpha = 0.72f),
        elevation = 12.dp,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(106.dp)
                    .background(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                VisionCyan.copy(alpha = 0.28f),
                                VisionSkyButton.copy(alpha = 0.10f),
                                Color.Transparent,
                            ),
                        ),
                        shape = CircleShape,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.img_home_mascot),
                    contentDescription = "Mobile Vision Mascot",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.size(98.dp),
                )
            }

            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(7.dp)
                            .clip(CircleShape)
                            .background(VisionCyan),
                    )
                    Text(
                        text = state.activeModel?.runtimeType?.engineName?.uppercase() ?: "LITERT 2.3 GPU/NPU • ORT 1.24",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = VisionCyan,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                Text(
                    text = state.activeModel?.fileName ?: "Ready for Local AI Vision",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold),
                    color = VisionTextPrimary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )

                Text(
                    text = state.activeModel?.let {
                        "${it.taskMode.title} • ${it.acceleratorLabel}"
                    } ?: "Import a .tflite (GPU/NPU) or .onnx model to begin.",
                    style = MaterialTheme.typography.bodySmall,
                    color = VisionTextSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )

                Spacer(modifier = Modifier.height(2.dp))

                IosGlassSurface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(44.dp)
                        .clip(RoundedCornerShape(13.dp))
                        .clickable(onClick = onPrimaryAction)
                        .testTag("home_btn_primary_action"),
                    shape = RoundedCornerShape(13.dp),
                    baseAlpha = 0.30f,
                    tintColor = VisionSkyButton,
                    accentBorderColor = VisionCyan,
                    elevation = 4.dp,
                ) {
                    Row(
                        modifier = Modifier.fillMaxSize(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(
                            imageVector = if (state.activeModel != null) Icons.Rounded.PlayArrow else Icons.Rounded.Layers,
                            contentDescription = null,
                            tint = VisionTextPrimary,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = if (state.activeModel != null) "Start Vision" else "Load Model",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = VisionTextPrimary,
                            maxLines = 1,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun HomeMenuGlassCard(
    title: String,
    subtitle: String,
    badgeText: String,
    icon: ImageVector,
    accentColor: Color,
    testTag: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    IosGlassSurface(
        modifier = modifier
            .height(114.dp)
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onClick)
            .testTag(testTag),
        shape = RoundedCornerShape(18.dp),
        baseAlpha = 0.16f,
        elevation = 8.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(12.dp),
            verticalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(38.dp)
                        .clip(RoundedCornerShape(11.dp))
                        .background(Color.White.copy(alpha = 0.14f)),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = icon,
                        contentDescription = title,
                        tint = accentColor,
                        modifier = Modifier.size(20.dp),
                    )
                }

                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(accentColor.copy(alpha = 0.16f))
                        .padding(horizontal = 7.dp, vertical = 3.dp),
                ) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = accentColor,
                        maxLines = 1,
                    )
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = VisionTextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = VisionTextSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

@Composable
private fun ActivePipelineSummaryCard(
    state: VisionUiState,
    overlay: VisionOverlayState,
    onOpenCamera: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onOpenCamera)
            .testTag("home_card_pipeline_summary"),
        shape = RoundedCornerShape(18.dp),
        baseAlpha = 0.14f,
        elevation = 6.dp,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 13.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                Text(
                    text = "ACTIVE PIPELINE",
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = VisionTextMuted,
                )
                Text(
                    text = "${state.activeTaskMode.title} • ${overlay.fps} FPS • ${"%.1f".format(overlay.latencyMs)}ms",
                    style = MonoMetricStyle,
                    color = VisionTextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                if (overlay.inferMs > 0f) {
                    Text(
                        text = "Prep ${"%.1f".format(overlay.preprocessMs)}ms • Infer ${"%.1f".format(overlay.inferMs)}ms • Dec ${"%.1f".format(overlay.decodeMs)}ms",
                        style = MaterialTheme.typography.labelSmall,
                        color = VisionCyan,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(1.dp)
                        .padding(top = 2.dp)
                        .background(VisionBorder.copy(alpha = 0.35f)),
                )
                Text(
                    text = "Tracked: ${overlay.analytics.trackedCount}  |  Zone Occupancy: ${overlay.analytics.zoneOccupancy}  |  Total: ${overlay.analytics.totalCounted}",
                    style = MaterialTheme.typography.bodySmall,
                    color = VisionTextSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(modifier = Modifier.width(8.dp))
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = "Open Camera Vision",
                tint = VisionTextMuted,
            )
        }
    }
}
