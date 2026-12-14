package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.model.ExecutionProviderOption
import com.example.ui.VisionUiState
import com.example.ui.components.IosGlassSurface
import com.example.ui.components.SectionOverline
import com.example.ui.components.VisionScreenBackdrop
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.ui.theme.MonoMetricStyle
import com.example.ui.theme.VisionBorder
import com.example.ui.theme.VisionBorderBright
import com.example.ui.theme.VisionCoral
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(
    state: VisionUiState,
    modelsDirectoryPath: String,
    onExecutionProviderChange: (ExecutionProviderOption) -> Unit,
    onThreadsChange: (Int) -> Unit,
    onConfidenceChange: (Float) -> Unit,
    onIouChange: (Float) -> Unit,
    onResolutionChange: (Int, Int) -> Unit,
    onToggleFrontCamera: () -> Unit,
    onToggleTrajectories: () -> Unit,
    onResetZoneAndCounters: () -> Unit,
    onClearFaceGallery: () -> Unit,
    modifier: Modifier = Modifier,
) {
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
                    Column {
                        Text(
                            text = "Runtime & Engine Settings",
                            style = MaterialTheme.typography.headlineMedium,
                            color = VisionTextPrimary,
                        )
                        Spacer(modifier = Modifier.height(2.dp))
                        Text(
                            text = "LiteRT 2.3 GPU/NPU • ONNX Runtime 1.24.3",
                            style = MaterialTheme.typography.bodyMedium,
                            color = VisionTextSecondary,
                        )
                    }
                }

                item { SectionOverline("EXECUTION PROVIDER & THREADS") }

                item {
                    SettingsCard {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Inference Accelerator",
                                style = MaterialTheme.typography.titleMedium,
                                color = VisionTextPrimary,
                            )
                            Text(
                                text = state.activeModel?.acceleratorLabel ?: state.metrics.providerActive,
                                style = MonoMetricStyle,
                                color = VisionCyan,
                            )
                        }

                        if (state.availableProviders.isNotEmpty()) {
                            Text(
                                text = "Detected EPs: ${state.availableProviders.joinToString(" • ")}",
                                style = MaterialTheme.typography.bodySmall,
                                color = VisionTextSecondary,
                            )
                        }

                        val epRows = ExecutionProviderOption.entries.chunked(2)
                        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            epRows.forEach { rowOptions ->
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                                ) {
                                    rowOptions.forEach { option ->
                                        val selected = state.settings.executionProvider == option
                                        IosGlassSurface(
                                            modifier = Modifier
                                                .weight(1f)
                                                .height(62.dp)
                                                .clip(RoundedCornerShape(12.dp))
                                                .clickable { onExecutionProviderChange(option) }
                                                .testTag("provider_${option.name.lowercase()}"),
                                            shape = RoundedCornerShape(12.dp),
                                            baseAlpha = if (selected) 0.26f else 0.12f,
                                            tintColor = if (selected) VisionSkyButton else null,
                                            accentBorderColor = if (selected) VisionCyan else null,
                                            elevation = if (selected) 6.dp else 2.dp,
                                        ) {
                                            Column(
                                                modifier = Modifier
                                                    .fillMaxSize()
                                                    .padding(horizontal = 10.dp, vertical = 8.dp),
                                                verticalArrangement = Arrangement.Center,
                                                horizontalAlignment = Alignment.Start,
                                            ) {
                                                Text(
                                                    text = option.label,
                                                    style = MaterialTheme.typography.labelLarge,
                                                    color = if (selected) VisionTextPrimary else VisionTextSecondary,
                                                    maxLines = 1,
                                                )
                                                Spacer(modifier = Modifier.height(2.dp))
                                                Text(
                                                    text = option.subtitle,
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = if (selected) VisionCyan else VisionTextSecondary.copy(alpha = 0.78f),
                                                    maxLines = 1,
                                                )
                                            }
                                        }
                                    }
                                    if (rowOptions.size == 1) {
                                        Spacer(modifier = Modifier.weight(1f))
                                    }
                                }
                            }
                        }

                        Text(
                            text = "LiteRT 2.3 (OpenCL GPU FP16 / NPU / XNNPACK Cache) • ORT 1.24.3 (Multi-Thread SIMD)",
                            style = MaterialTheme.typography.labelSmall,
                            color = VisionEmerald,
                        )

                        Spacer(modifier = Modifier.height(4.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "Worker & XNNPACK Threads",
                                style = MaterialTheme.typography.titleSmall,
                                color = VisionTextPrimary,
                            )
                            Text(
                                text = "${state.settings.numThreads}",
                                style = MonoMetricStyle,
                                color = VisionCyan,
                            )
                        }
                        Slider(
                            value = state.settings.numThreads.toFloat(),
                            onValueChange = { onThreadsChange(it.roundToInt()) },
                            valueRange = 1f..8f,
                            steps = 6,
                            colors = SliderDefaults.colors(
                                thumbColor = Color.White,
                                activeTrackColor = VisionSkyButton,
                                inactiveTrackColor = Color.White.copy(alpha = 0.24f),
                            ),
                        )
                    }
                }

                item { SectionOverline("DECODER THRESHOLDS") }

                item {
                    SettingsCard {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text("Confidence Threshold", style = MaterialTheme.typography.titleSmall, color = VisionTextPrimary)
                            Text("${"%.2f".format(state.settings.confidenceThreshold)}", style = MonoMetricStyle, color = VisionCyan)
                        }
                        Slider(
                            value = state.settings.confidenceThreshold,
                            onValueChange = onConfidenceChange,
                            valueRange = 0.15f..0.95f,
                            colors = SliderDefaults.colors(
                                thumbColor = Color.White,
                                activeTrackColor = VisionSkyButton,
                                inactiveTrackColor = Color.White.copy(alpha = 0.24f),
                            ),
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text("NMS IoU Threshold", style = MaterialTheme.typography.titleSmall, color = VisionTextPrimary)
                            Text("${"%.2f".format(state.settings.iouThreshold)}", style = MonoMetricStyle, color = VisionEmerald)
                        }
                        Slider(
                            value = state.settings.iouThreshold,
                            onValueChange = onIouChange,
                            valueRange = 0.15f..0.85f,
                            colors = SliderDefaults.colors(
                                thumbColor = Color.White,
                                activeTrackColor = VisionEmerald,
                                inactiveTrackColor = Color.White.copy(alpha = 0.24f),
                            ),
                        )
                    }
                }

                item { SectionOverline("CAMERAX & OVERLAYS") }

                item {
                    SettingsCard {
                        Text("Analysis Resolution", style = MaterialTheme.typography.titleSmall, color = VisionTextPrimary)
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            val resOptions = listOf(640 to 480, 1280 to 720)
                            resOptions.forEach { (w, h) ->
                                val selected = state.settings.targetResolutionWidth == w && state.settings.targetResolutionHeight == h
                                IosGlassSurface(
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(44.dp)
                                        .clip(RoundedCornerShape(12.dp))
                                        .clickable { onResolutionChange(w, h) },
                                    shape = RoundedCornerShape(12.dp),
                                    baseAlpha = if (selected) 0.25f else 0.12f,
                                    tintColor = if (selected) VisionSkyButton else null,
                                    accentBorderColor = if (selected) VisionCyan else null,
                                    elevation = if (selected) 6.dp else 2.dp,
                                ) {
                                    Box(
                                        modifier = Modifier.fillMaxSize(),
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Text(
                                            text = "${w}x$h",
                                            style = MonoMetricStyle,
                                            color = if (selected) VisionTextPrimary else VisionTextSecondary,
                                        )
                                    }
                                }
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Front-Facing Camera", style = MaterialTheme.typography.titleSmall, color = VisionTextPrimary)
                                Text("Mirrors preview and coordinates automatically", style = MaterialTheme.typography.bodySmall, color = VisionTextSecondary)
                            }
                            Switch(
                                checked = state.settings.useFrontCamera,
                                onCheckedChange = { onToggleFrontCamera() },
                                colors = SwitchDefaults.colors(
                                    checkedThumbColor = Color.White,
                                    checkedTrackColor = VisionSkyButton,
                                    uncheckedThumbColor = Color.White,
                                    uncheckedTrackColor = Color.White.copy(alpha = 0.22f),
                                ),
                            )
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Render Tracking Trajectories", style = MaterialTheme.typography.titleSmall, color = VisionTextPrimary)
                                Text("Draw historical motion paths behind tracked IDs", style = MaterialTheme.typography.bodySmall, color = VisionTextSecondary)
                            }
                            Switch(
                                checked = state.settings.showTrajectories,
                                onCheckedChange = { onToggleTrajectories() },
                                colors = SwitchDefaults.colors(
                                    checkedThumbColor = Color.White,
                                    checkedTrackColor = VisionSkyButton,
                                    uncheckedThumbColor = Color.White,
                                    uncheckedTrackColor = Color.White.copy(alpha = 0.22f),
                                ),
                            )
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            OutlinedButton(
                                onClick = onResetZoneAndCounters,
                                modifier = Modifier.weight(1f).height(44.dp),
                                border = BorderStroke(1.dp, VisionCyan.copy(alpha = 0.6f)),
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionCyan),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Text("Reset Zone & Line")
                            }
                            OutlinedButton(
                                onClick = onClearFaceGallery,
                                modifier = Modifier.weight(1f).height(44.dp),
                                border = BorderStroke(1.dp, VisionCoral.copy(alpha = 0.6f)),
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = VisionCoral),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Text("Clear Faces (${state.enrolledFaces.size})")
                            }
                        }
                    }
                }

                item { SectionOverline("MODEL & CONVERSION SETUP GUIDE (.TFLITE / .ONNX)") }

                item {
                    SettingsCard {
                        Text(
                            text = "How to Load Accelerated .tflite & .onnx Models",
                            style = MaterialTheme.typography.titleMedium,
                            color = VisionTextPrimary,
                        )
                        Text(
                            text = "1. Export with tools/convert_model.py (LiteRT GPU FP16 or NPU INT8 + pruning for maximum FPS), or tap Import .tflite / .onnx in the Models tab.",
                            style = MaterialTheme.typography.bodySmall,
                            color = VisionTextSecondary,
                        )
                        Text(
                            text = modelsDirectoryPath,
                            style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                            color = VisionCyan,
                        )
                        Text(
                            text = "2. Pair an optional <model_name>.json manifest (or <model_name>.txt labels file) generated by the converter:",
                            style = MaterialTheme.typography.bodySmall,
                            color = VisionTextSecondary,
                        )
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .background(Color.Black.copy(alpha = 0.22f))
                                .border(1.dp, VisionBorder, RoundedCornerShape(10.dp)),
                        ) {
                            Text(
                                text = """
{
  "name": "yolo11n_litert_gpu_fp16_416.tflite",
  "task": "object_detection",
  "precision": "FP16",
  "decoder": "yolo_v8",
  "inputWidth": 416,
  "inputHeight": 416,
  "layout": "NHWC",
  "labels": ["person", "bicycle", "car", ...]
}
                                """.trimIndent(),
                                style = MaterialTheme.typography.labelSmall.copy(
                                    fontFamily = JetBrainsMonoFontFamily,
                                    fontSize = 10.sp,
                                ),
                                color = VisionCyan,
                                modifier = Modifier.padding(10.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SettingsCard(
    content: @Composable () -> Unit,
) {
    IosGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        baseAlpha = 0.16f,
        elevation = 8.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            content()
        }
    }
}
