package com.example.ui.screens

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.rounded.AccessibilityNew
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.CenterFocusStrong
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Description
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Hub
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.model.OnnxModelMetadata
import com.example.model.RecentModelEntry
import com.example.model.VisionTaskMode
import com.example.ui.VisionUiState
import com.example.ui.components.IosGlassSurface
import com.example.ui.components.SectionOverline
import com.example.ui.components.StatusPillBadge
import com.example.ui.components.VisionScreenBackdrop
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.ui.theme.MonoMetricStyle
import com.example.ui.theme.VisionBorderBright
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionSurface
import com.example.ui.theme.VisionSurfaceElevated
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelsScreen(
    state: VisionUiState,
    modelsDirectoryPath: String,
    onHotSwapModel: (RecentModelEntry) -> Unit,
    onImportOnnxUri: (android.net.Uri) -> Unit,
    onImportManifestUri: (android.net.Uri, RecentModelEntry?) -> Unit,
    onSelectLiveCamera: () -> Unit,
    onSelectStaticImageUri: (android.net.Uri) -> Unit,
    modifier: Modifier = Modifier,
) {
    var showHotSwapSheet by remember { mutableStateOf(false) }

    val onnxPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri ->
        uri?.let {
            onImportOnnxUri(it)
            showHotSwapSheet = false
        }
    }

    val manifestPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri ->
        uri?.let {
            val activeEntry = state.recentModels.firstOrNull { m -> m.filePath == state.activeModel?.filePath }
            onImportManifestUri(it, activeEntry)
            showHotSwapSheet = false
        }
    }

    val galleryPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(onSelectStaticImageUri)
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
                    top = statusTop + 14.dp,
                    bottom = navBottom + 104.dp,
                ),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                item {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        Text(
                            text = "Model & Input Source",
                            style = MaterialTheme.typography.headlineMedium,
                            color = VisionTextPrimary,
                        )
                        Spacer(modifier = Modifier.height(2.dp))
                        Text(
                            text = "Dynamic ONNX Engine • On-Device CV",
                            style = MaterialTheme.typography.bodyMedium,
                            color = VisionTextSecondary,
                        )
                    }
                }

                if (state.isModelLoading) {
                    item {
                        LinearProgressIndicator(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(4.dp)),
                            color = VisionEmerald,
                            trackColor = VisionSurfaceElevated,
                        )
                    }
                }

                item {
                    ActiveModelCard(
                        activeModel = state.activeModel,
                        onHotSwapClick = { showHotSwapSheet = true },
                    )
                }

                item {
                    SectionOverline(
                        text = "CHOOSE INPUT SOURCE",
                        modifier = Modifier.padding(top = 4.dp),
                    )
                }

                item {
                    InputSourceCard(
                        title = "Live Camera Stream",
                        subtitle = "Real-Time CameraX",
                        icon = Icons.Rounded.CameraAlt,
                        accentColor = VisionEmerald,
                        testTag = "btn_live_camera_stream",
                        onClick = onSelectLiveCamera,
                    )
                }

                item {
                    InputSourceCard(
                        title = "Choose Image from Gallery",
                        subtitle = "Static Mode",
                        icon = Icons.Rounded.PhotoLibrary,
                        accentColor = VisionCyan,
                        testTag = "btn_choose_gallery_image",
                        onClick = {
                            galleryPickerLauncher.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        },
                    )
                }

                item {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 4.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        SectionOverline(text = "RECENT MODELS (ONNX)")
                        IosGlassSurface(
                            shape = RoundedCornerShape(10.dp),
                            baseAlpha = 0.18f,
                            accentBorderColor = VisionCyan,
                            elevation = 4.dp,
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .clickable { onnxPickerLauncher.launch(arrayOf("*/*")) }
                                .testTag("btn_import_onnx_inline"),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Add,
                                    contentDescription = "Import ONNX model",
                                    tint = VisionCyan,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = "Import .onnx",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = VisionCyan,
                                )
                            }
                        }
                    }
                }

                if (state.recentModels.isEmpty()) {
                    item {
                        EmptyModelsCard(
                            modelsDirectoryPath = modelsDirectoryPath,
                            onImportOnnx = { onnxPickerLauncher.launch(arrayOf("*/*")) },
                            onImportManifest = { manifestPickerLauncher.launch(arrayOf("application/json", "text/plain", "*/*")) },
                        )
                    }
                } else {
                    items(state.recentModels, key = { it.filePath }) { entry ->
                        val isActive = entry.filePath == state.activeModel?.filePath
                        RecentModelCard(
                            entry = entry,
                            isActive = isActive,
                            onClick = { onHotSwapModel(entry) },
                        )
                    }
                }
            }
        }
    }

    if (showHotSwapSheet) {
        ModalBottomSheet(
            onDismissRequest = { showHotSwapSheet = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
            containerColor = VisionSurface.copy(alpha = 0.96f),
            contentColor = VisionTextPrimary,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    text = "Hot-Swap ONNX Model",
                    style = MaterialTheme.typography.titleLarge,
                    color = VisionTextPrimary,
                )
                Text(
                    text = "Load a local .onnx model or attach a .json manifest / .txt labels file without restarting CameraX.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = VisionTextSecondary,
                )
                Button(
                    onClick = { onnxPickerLauncher.launch(arrayOf("*/*")) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("sheet_import_onnx"),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = VisionSkyButton,
                        contentColor = Color.White,
                    ),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("Load .onnx File from Device", fontWeight = FontWeight.SemiBold)
                }
                OutlinedButton(
                    onClick = { manifestPickerLauncher.launch(arrayOf("application/json", "text/plain", "*/*")) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("sheet_import_manifest"),
                    border = BorderStroke(1.dp, VisionCyan.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionCyan),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Icon(Icons.Rounded.Description, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("Attach Manifest (.json) or Labels (.txt)")
                }

                if (state.recentModels.isNotEmpty()) {
                    SectionOverline(
                        text = "AVAILABLE LOCAL MODELS",
                        modifier = Modifier.padding(top = 6.dp),
                    )
                    state.recentModels.forEach { entry ->
                        RecentModelCard(
                            entry = entry,
                            isActive = entry.filePath == state.activeModel?.filePath,
                            onClick = {
                                onHotSwapModel(entry)
                                showHotSwapSheet = false
                            },
                        )
                    }
                }
                Spacer(modifier = Modifier.height(18.dp))
            }
        }
    }
}

@Composable
private fun ActiveModelCard(
    activeModel: OnnxModelMetadata?,
    onHotSwapClick: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        baseAlpha = 0.16f,
        elevation = 10.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = "ACTIVE MODEL:",
                style = MaterialTheme.typography.labelMedium,
                color = VisionTextMuted,
            )

            if (activeModel == null) {
                Text(
                    text = "No ONNX Model Loaded",
                    style = MaterialTheme.typography.titleLarge,
                    color = VisionTextPrimary,
                )
                Text(
                    text = "Import any .onnx model (YOLO, UltraFace, MobileNet, Pose) to start real-time local inference.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = VisionTextSecondary,
                )
                StatusPillBadge(
                    text = "Awaiting .onnx Model",
                    isPositive = false,
                )
            } else {
                Text(
                    text = "${activeModel.fileName} (${activeModel.precisionLabel})",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold),
                    color = VisionTextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "Task: ${activeModel.taskMode.title}",
                        style = MaterialTheme.typography.bodyMedium,
                        color = VisionTextSecondary,
                    )
                    val outShape = activeModel.outputSpecs.firstOrNull()?.formattedShape()
                    Text(
                        text = if (outShape != null) {
                            "${activeModel.inputTensorShapeText}  →  $outShape"
                        } else {
                            activeModel.inputTensorShapeText
                        },
                        style = MonoMetricStyle,
                        color = VisionTextSecondary,
                    )
                    if (activeModel.labels.isNotEmpty()) {
                        val preview = if (activeModel.labels.size <= 5) {
                            activeModel.labels.joinToString(", ")
                        } else {
                            "${activeModel.labels.take(4).joinToString(", ")} (+${activeModel.labels.size - 4} more)"
                        }
                        Text(
                            text = "Classes (${activeModel.labels.size}): $preview",
                            style = MaterialTheme.typography.bodySmall,
                            color = VisionTextPrimary,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        text = activeModel.acceleratorLabel,
                        style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                        color = VisionCyan,
                    )
                }
                StatusPillBadge(
                    text = activeModel.manifestStatusText,
                    isPositive = activeModel.manifestValid,
                )
            }

            Spacer(modifier = Modifier.height(2.dp))

            IosGlassSurface(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .clickable(onClick = onHotSwapClick)
                    .testTag("btn_hot_swap_model"),
                shape = RoundedCornerShape(14.dp),
                baseAlpha = 0.24f,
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
                        imageVector = Icons.Rounded.SwapHoriz,
                        contentDescription = "Hot-Swap Model",
                        tint = VisionTextPrimary,
                        modifier = Modifier.size(19.dp),
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Hot-Swap Model",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = VisionTextPrimary,
                    )
                }
            }
        }
    }
}

@Composable
private fun InputSourceCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    accentColor: Color,
    testTag: String,
    onClick: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .testTag(testTag),
        shape = RoundedCornerShape(16.dp),
        baseAlpha = 0.15f,
        elevation = 8.dp,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(42.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.White.copy(alpha = 0.14f)),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = title,
                    tint = accentColor,
                    modifier = Modifier.size(22.dp),
                )
            }
            Spacer(modifier = Modifier.width(14.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium,
                    color = VisionTextPrimary,
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = VisionTextSecondary,
                )
            }
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = null,
                tint = VisionTextMuted,
            )
        }
    }
}

@Composable
private fun RecentModelCard(
    entry: RecentModelEntry,
    isActive: Boolean,
    onClick: () -> Unit,
) {
    val taskIcon = when (entry.taskName) {
        VisionTaskMode.POSE_ESTIMATION.name -> Icons.Rounded.AccessibilityNew
        VisionTaskMode.FACE_RECOGNITION.name -> Icons.Rounded.Face
        VisionTaskMode.CLASSIFICATION.name -> Icons.Rounded.Hub
        else -> Icons.Rounded.CenterFocusStrong
    }
    IosGlassSurface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .testTag("recent_model_${entry.fileName}"),
        shape = RoundedCornerShape(16.dp),
        baseAlpha = if (isActive) 0.24f else 0.14f,
        tintColor = if (isActive) VisionSkyButton else null,
        accentBorderColor = if (isActive) VisionCyan else null,
        elevation = if (isActive) 10.dp else 6.dp,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 13.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(Color.White.copy(alpha = 0.14f)),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = taskIcon,
                    contentDescription = null,
                    tint = if (isActive) VisionCyan else VisionTextPrimary,
                    modifier = Modifier.size(20.dp),
                )
            }
            Spacer(modifier = Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "${entry.fileName} (${entry.precisionLabel})",
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = VisionTextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = entry.summaryText.ifBlank { "Local ONNX Model" },
                    style = MaterialTheme.typography.bodySmall,
                    color = VisionTextSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            if (isActive) {
                Icon(
                    imageVector = Icons.Rounded.CheckCircle,
                    contentDescription = "Active",
                    tint = VisionCyan,
                    modifier = Modifier.size(20.dp),
                )
            } else {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                    contentDescription = "Load model",
                    tint = VisionTextMuted,
                )
            }
        }
    }
}

@Composable
private fun EmptyModelsCard(
    modelsDirectoryPath: String,
    onImportOnnx: () -> Unit,
    onImportManifest: () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        baseAlpha = 0.15f,
        elevation = 8.dp,
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                text = "No .onnx files found in local storage",
                style = MaterialTheme.typography.titleMedium,
                color = VisionTextPrimary,
            )
            Text(
                text = "Tap Import .onnx above to load a YOLOv8/v11, UltraFace, MobileNet, or Pose ONNX model, or place models + optional .json manifest / .txt labels in:",
                style = MaterialTheme.typography.bodySmall,
                color = VisionTextSecondary,
            )
            Text(
                text = modelsDirectoryPath,
                style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                color = VisionCyan,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                OutlinedButton(
                    onClick = onImportOnnx,
                    modifier = Modifier.weight(1f).height(44.dp),
                    border = BorderStroke(1.dp, VisionEmerald.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionEmerald),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text("Import .onnx", style = MaterialTheme.typography.labelLarge)
                }
                OutlinedButton(
                    onClick = onImportManifest,
                    modifier = Modifier.weight(1f).height(44.dp),
                    border = BorderStroke(1.dp, VisionBorderBright),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionTextSecondary),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text("Attach JSON/TXT", style = MaterialTheme.typography.labelLarge)
                }
            }
        }
    }
}
