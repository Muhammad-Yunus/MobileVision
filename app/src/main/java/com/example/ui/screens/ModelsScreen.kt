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
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.sp
import com.example.data.SettingsRepository
import com.example.model.ModelRuntimeType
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
import com.example.ui.theme.VisionBorder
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
    onImportOnnxUri: (Uri) -> Unit,
    onImportManifestUri: (Uri, RecentModelEntry?) -> Unit,
    onSelectLiveCamera: () -> Unit,
    onSelectStaticImageUri: (Uri) -> Unit,
    onSaveColabUrl: (String) -> Unit = {},
    onColabLaunchError: (String) -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    var showHotSwapSheet by remember { mutableStateOf(false) }
    var showConvertSheet by remember { mutableStateOf(false) }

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
                            text = "Dual-Engine Runtime • LiteRT 2.3 & ORT 1.24",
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
                        onOpenConvertStudio = { showConvertSheet = true },
                        onOpenColab = {
                            launchColabBrowser(
                                context = context,
                                rawUrl = state.settings.colabNotebookUrl,
                                onError = onColabLaunchError,
                            )
                        },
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
                        SectionOverline(text = "RECENT MODELS (.TFLITE / .ONNX)")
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
                                    contentDescription = "Import LiteRT or ONNX model",
                                    tint = VisionCyan,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = "Import Model",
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
                    text = "Hot-Swap Vision Model",
                    style = MaterialTheme.typography.titleLarge,
                    color = VisionTextPrimary,
                )
                Text(
                    text = "Load a local .tflite (LiteRT GPU/NPU) or .onnx model, or attach a .json manifest / .txt labels file without restarting CameraX.",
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
                    Text("Load .tflite or .onnx File", fontWeight = FontWeight.SemiBold)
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
    if (showConvertSheet) {
        ConvertAndOptimizeModalSheet(
            savedColabInput = state.settings.colabNotebookUrl,
            onDismiss = { showConvertSheet = false },
            onOpenImport = {
                showConvertSheet = false
                onnxPickerLauncher.launch(arrayOf("*/*"))
            },
            onOpenColab = { input ->
                onSaveColabUrl(input)
                launchColabBrowser(
                    context = context,
                    rawUrl = input,
                    onError = onColabLaunchError,
                )
            },
        )
    }
}

private fun launchColabBrowser(
    context: Context,
    rawUrl: String,
    onError: (String) -> Unit,
) {
    val resolvedUrl = SettingsRepository.resolveColabNotebookUrl(rawUrl)
    runCatching {
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(resolvedUrl)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }.onFailure { err ->
        onError("Unable to open Google Colab: ${err.message ?: "No browser app found"}")
    }
}

@Composable
private fun ActiveModelCard(
    activeModel: OnnxModelMetadata?,
    onHotSwapClick: () -> Unit,
    onOpenConvertStudio: () -> Unit,
    onOpenColab: () -> Unit,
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
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "ACTIVE MODEL:",
                    style = MaterialTheme.typography.labelMedium,
                    color = VisionTextMuted,
                )
                if (activeModel != null) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(VisionCyan.copy(alpha = 0.18f))
                            .padding(horizontal = 8.dp, vertical = 3.dp),
                    ) {
                        Text(
                            text = activeModel.runtimeType.engineName,
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                            color = VisionCyan,
                        )
                    }
                }
            }

            if (activeModel == null) {
                Text(
                    text = "No Vision Model Loaded",
                    style = MaterialTheme.typography.titleLarge,
                    color = VisionTextPrimary,
                )
                Text(
                    text = "Import any .tflite (GPU/NPU LiteRT) or .onnx model (YOLO, UltraFace, MobileNet, Pose) to start local inference.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = VisionTextSecondary,
                )
                StatusPillBadge(
                    text = "Awaiting .tflite / .onnx Model",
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

            OutlinedButton(
                onClick = onOpenConvertStudio,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("btn_convert_studio"),
                border = BorderStroke(1.dp, VisionEmerald.copy(alpha = 0.65f)),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionEmerald),
                shape = RoundedCornerShape(14.dp),
            ) {
                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text("Convert, Prune & Quantize (.pt / .onnx)", fontWeight = FontWeight.SemiBold)
            }

            OutlinedButton(
                onClick = onOpenColab,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("btn_open_colab"),
                border = BorderStroke(1.dp, VisionCyan.copy(alpha = 0.65f)),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionCyan),
                shape = RoundedCornerShape(14.dp),
            ) {
                Icon(Icons.AutoMirrored.Rounded.OpenInNew, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text("Open Model Converter in Google Colab", fontWeight = FontWeight.SemiBold)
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
                text = "No .tflite or .onnx files found in local storage",
                style = MaterialTheme.typography.titleMedium,
                color = VisionTextPrimary,
            )
            Text(
                text = "Tap Import Model above to load a LiteRT (.tflite GPU/NPU) or ONNX (.onnx) model, or optimize with tools/convert_model.py:",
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
                    modifier = Modifier.weight(1f).height(48.dp),
                    border = BorderStroke(1.dp, VisionEmerald.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionEmerald),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text("Import Model", style = MaterialTheme.typography.labelLarge)
                }
                OutlinedButton(
                    onClick = onImportManifest,
                    modifier = Modifier.weight(1f).height(48.dp),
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

private enum class ConvertTargetPreset(
    val cliFlag: String,
    val label: String,
    val subtitle: String,
    val runtime: ModelRuntimeType,
) {
    LITERT_GPU_FP16("litert_gpu_fp16", "GPU FP16 (.tflite)", "OpenCL/GL • Best FPS", ModelRuntimeType.LITERT),
    LITERT_NPU_INT8("litert_npu_int8", "NPU INT8 (.tflite)", "Full-INT8 Calibrated", ModelRuntimeType.LITERT),
    LITERT_XNNPACK("litert_cpu_xnnpack", "NEON SIMD (.tflite)", "ARM XNNPACK Cache", ModelRuntimeType.LITERT),
    ONNX_INT8("onnx_int8", "ONNX INT8 (.onnx)", "ORT QDQ Static INT8", ModelRuntimeType.ONNX_RUNTIME),
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ConvertAndOptimizeModalSheet(
    savedColabInput: String,
    onDismiss: () -> Unit,
    onOpenImport: () -> Unit,
    onOpenColab: (String) -> Unit,
) {
    val clipboardManager = LocalClipboardManager.current
    var sourceIsPt by remember { mutableStateOf(true) }
    var target by remember { mutableStateOf(ConvertTargetPreset.LITERT_GPU_FP16) }
    var imgsz by remember { mutableStateOf(416) }
    var prunePct by remember { mutableStateOf(25) }
    var copiedFeedback by remember { mutableStateOf(false) }
    var colabInput by remember(savedColabInput) { mutableStateOf(savedColabInput) }

    val inputName = if (sourceIsPt) "yolo11n.pt" else "yolo11n.onnx"
    val effectivePrune = if (sourceIsPt) prunePct else 0
    val command = buildString {
        append("python tools/convert_model.py --input $inputName --target ${target.cliFlag} --imgsz $imgsz")
        if (effectivePrune > 0) {
            append(" --prune ${"%.2f".format(effectivePrune / 100f)} --prune-method structured")
        }
        if (target == ConvertTargetPreset.LITERT_NPU_INT8 || target == ConvertTargetPreset.ONNX_INT8) {
            append(" --calib-dir ./calib_images")
        }
    }

    val estimatedSpeedup = when (target) {
        ConvertTargetPreset.LITERT_GPU_FP16 -> when (imgsz) {
            320 -> "Est. ~28–45 FPS (4x fewer FLOPs + GPU OpenCL FP16)"
            416 -> "Est. ~18–30 FPS (2.4x fewer FLOPs + GPU OpenCL FP16)"
            else -> "Est. ~12–18 FPS (GPU OpenCL FP16)"
        }
        ConvertTargetPreset.LITERT_NPU_INT8 -> when (imgsz) {
            320 -> "Est. ~30–50 FPS (4x INT8 size + NPU/NEON dotprod)"
            416 -> "Est. ~18–32 FPS (Full-INT8 + NPU/NEON dotprod)"
            else -> "Est. ~12–20 FPS (Full-INT8 NPU/NEON)"
        }
        ConvertTargetPreset.LITERT_XNNPACK -> "Est. ~10–18 FPS (XNNPACK NEON + weight cache)"
        ConvertTargetPreset.ONNX_INT8 -> "Est. ~8–14 FPS (ORT QDQ INT8 + multi-thread XNNPACK)"
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
        containerColor = VisionSurface.copy(alpha = 0.97f),
        contentColor = VisionTextPrimary,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, tint = VisionEmerald)
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "Convert, Prune & Quantize Studio",
                    style = MaterialTheme.typography.titleLarge,
                    color = VisionTextPrimary,
                )
            }
            Text(
                text = "Optimize YOLO11n / YOLOv8n for Mobile GPU (OpenCL FP16), NPU (INT8), or NEON SIMD, then import the emitted .tflite/.onnx + .json manifest.",
                style = MaterialTheme.typography.bodySmall,
                color = VisionTextSecondary,
            )

            SectionOverline("1. SOURCE MODEL FORMAT")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                listOf(true to "PyTorch (.pt) + Pruning", false to "Existing (.onnx)").forEach { (isPt, label) ->
                    val selected = sourceIsPt == isPt
                    StudioOptionChip(
                        title = label,
                        selected = selected,
                        onClick = {
                            sourceIsPt = isPt
                            copiedFeedback = false
                        },
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            SectionOverline("2. HARDWARE ACCELERATOR & QUANTIZATION")
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                ConvertTargetPreset.entries.chunked(2).forEach { row ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        row.forEach { item ->
                            StudioOptionChip(
                                title = item.label,
                                subtitle = item.subtitle,
                                selected = target == item,
                                onClick = {
                                    target = item
                                    copiedFeedback = false
                                },
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }
            }

            SectionOverline("3. INPUT RESOLUTION & BACKBONE PRUNING")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                listOf(320, 416, 640).forEach { sz ->
                    StudioOptionChip(
                        title = "${sz}x$sz",
                        selected = imgsz == sz,
                        onClick = {
                            imgsz = sz
                            copiedFeedback = false
                        },
                        modifier = Modifier.weight(1f),
                    )
                }
            }
            if (sourceIsPt) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    listOf(0, 20, 35, 50).forEach { pct ->
                        StudioOptionChip(
                            title = if (pct == 0) "0% Prune" else "-$pct% L2",
                            selected = prunePct == pct,
                            onClick = {
                                prunePct = pct
                                copiedFeedback = false
                            },
                            modifier = Modifier.weight(1f),
                        )
                    }
                }
            } else {
                Text(
                    text = "Note: Structured Conv2d pruning + BN recalibration requires .pt source; .onnx converts directly to target quantization.",
                    style = MaterialTheme.typography.labelSmall,
                    color = VisionTextMuted,
                )
            }

            IosGlassSurface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                baseAlpha = 0.18f,
                accentBorderColor = VisionEmerald,
                elevation = 2.dp,
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(Icons.Rounded.Speed, contentDescription = null, tint = VisionEmerald, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = estimatedSpeedup,
                        style = MaterialTheme.typography.labelMedium,
                        color = VisionEmerald,
                    )
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.Black.copy(alpha = 0.30f))
                    .border(1.dp, VisionBorder, RoundedCornerShape(12.dp))
                    .padding(12.dp),
            ) {
                Text(
                    text = command,
                    style = MaterialTheme.typography.labelSmall.copy(
                        fontFamily = JetBrainsMonoFontFamily,
                        fontSize = 11.sp,
                    ),
                    color = VisionCyan,
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Button(
                    onClick = {
                        clipboardManager.setText(AnnotatedString(command))
                        copiedFeedback = true
                    },
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("btn_copy_convert_cmd"),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = VisionSkyButton,
                        contentColor = Color.White,
                    ),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Icon(Icons.Rounded.ContentCopy, contentDescription = null, modifier = Modifier.size(17.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(if (copiedFeedback) "Command Copied!" else "Copy CLI Command", fontWeight = FontWeight.SemiBold)
                }

                OutlinedButton(
                    onClick = onOpenImport,
                    modifier = Modifier
                        .height(48.dp)
                        .testTag("btn_import_after_convert"),
                    border = BorderStroke(1.dp, VisionCyan.copy(alpha = 0.7f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionCyan),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Text("Import Result", fontWeight = FontWeight.SemiBold)
                }
            }

            SectionOverline("4. RUN IN GOOGLE COLAB (UPLOAD .PT / DOWNLOAD .TFLITE)")
            OutlinedTextField(
                value = colabInput,
                onValueChange = { colabInput = it },
                label = { Text("GitHub Repo (owner/repo) or Colab URL") },
                placeholder = { Text("owner/repo (optional — blank opens Colab)") },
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
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("input_colab_url"),
            )
            Text(
                text = "Target: ${SettingsRepository.resolveColabNotebookUrl(colabInput)}",
                style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily, fontSize = 10.sp),
                color = VisionTextMuted,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            Button(
                onClick = { onOpenColab(colabInput) },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("btn_open_colab_sheet"),
                colors = ButtonDefaults.buttonColors(
                    containerColor = VisionEmerald,
                    contentColor = Color(0xFF062019),
                ),
                shape = RoundedCornerShape(14.dp),
            ) {
                Icon(Icons.AutoMirrored.Rounded.OpenInNew, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text("Open Colab Notebook", fontWeight = FontWeight.Bold)
            }

            Spacer(modifier = Modifier.height(14.dp))
        }
    }
}

@Composable
private fun StudioOptionChip(
    title: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    subtitle: String? = null,
) {
    IosGlassSurface(
        modifier = modifier
            .height(if (subtitle != null) 56.dp else 48.dp)
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(12.dp),
        baseAlpha = if (selected) 0.28f else 0.12f,
        tintColor = if (selected) VisionSkyButton else null,
        accentBorderColor = if (selected) VisionCyan else null,
        elevation = if (selected) 4.dp else 1.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.Start,
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                color = if (selected) VisionTextPrimary else VisionTextSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (subtitle != null) {
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.labelSmall,
                    color = if (selected) VisionCyan else VisionTextMuted,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}
