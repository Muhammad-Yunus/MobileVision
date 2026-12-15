package com.example.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.model.LineCrossingConfig
import com.example.model.LineDirectionMode
import com.example.model.ZoneDirectionMode
import com.example.model.ZonePolygonConfig
import com.example.ui.theme.VisionAmber
import com.example.ui.theme.VisionBorderBright
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionEmerald
import com.example.ui.theme.VisionIcons
import com.example.ui.theme.VisionSkyButton
import com.example.ui.theme.VisionTextMuted
import com.example.ui.theme.VisionTextPrimary
import com.example.ui.theme.VisionTextSecondary

@Composable
fun LineZoneControlCard(
    lineConfig: LineCrossingConfig,
    zoneConfig: ZonePolygonConfig,
    onSelectPreset: (enableLine: Boolean, enableZone: Boolean) -> Unit,
    onLineEnabledChange: (Boolean) -> Unit,
    onZoneEnabledChange: (Boolean) -> Unit,
    onLineDirectionChange: (LineDirectionMode) -> Unit,
    onToggleLineFlip: () -> Unit,
    onZoneDirectionChange: (ZoneDirectionMode) -> Unit,
    onResetGeometry: () -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val lineOnlySelected = lineConfig.enabled && !zoneConfig.enabled
    val zoneOnlySelected = !lineConfig.enabled && zoneConfig.enabled
    val bothSelected = lineConfig.enabled && zoneConfig.enabled

    IosGlassSurface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        baseAlpha = 0.72f,
        overCamera = true,
        elevation = 14.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 340.dp)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            // Header
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Line & Zone Controls",
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = VisionTextPrimary,
                    )
                    Text(
                        text = "Toggle mode, drag handles on screen, set direction",
                        style = MaterialTheme.typography.labelSmall,
                        color = VisionTextSecondary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .defaultMinSize(minHeight = 48.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color.White.copy(alpha = 0.10f))
                            .clickable(onClick = onResetGeometry)
                            .padding(horizontal = 10.dp, vertical = 8.dp)
                            .testTag("btn_reset_line_zone_geometry"),
                        contentAlignment = Alignment.Center,
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Rounded.Refresh,
                                contentDescription = "Reset line and zone geometry",
                                tint = VisionCyan,
                                modifier = Modifier.size(15.dp),
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = "Reset",
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = VisionTextPrimary,
                            )
                        }
                    }

                    IconButton(
                        onClick = onClose,
                        modifier = Modifier
                            .size(48.dp)
                            .testTag("btn_close_line_zone_sheet"),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Close line and zone controls",
                            tint = VisionTextSecondary,
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
            }

            // Quick Counting Mode Selection
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                ControlPillChip(
                    label = "Line Crossing",
                    selected = lineOnlySelected,
                    accent = VisionCyan,
                    onClick = { onSelectPreset(true, false) },
                    testTag = "chip_mode_line_only",
                )
                ControlPillChip(
                    label = "Zone Counting",
                    selected = zoneOnlySelected,
                    accent = VisionAmber,
                    onClick = { onSelectPreset(false, true) },
                    testTag = "chip_mode_zone_only",
                )
                ControlPillChip(
                    label = "Both",
                    selected = bothSelected,
                    accent = VisionEmerald,
                    onClick = { onSelectPreset(true, true) },
                    testTag = "chip_mode_both",
                )
            }

            HorizontalDivider(color = Color.White.copy(alpha = 0.14f))

            // Line Crossing Toggle & Direction
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Line Crossing",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = VisionCyan,
                        )
                        Text(
                            text = if (lineConfig.enabled) {
                                "Drag L1 & L2 circles on viewport to place ends"
                            } else {
                                "Line overlay & counting disabled"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = VisionTextMuted,
                        )
                    }
                    Switch(
                        checked = lineConfig.enabled,
                        onCheckedChange = onLineEnabledChange,
                        modifier = Modifier.testTag("switch_line_enabled"),
                        colors = SwitchDefaults.colors(
                            checkedThumbColor = Color.White,
                            checkedTrackColor = VisionSkyButton,
                            uncheckedThumbColor = VisionTextSecondary,
                            uncheckedTrackColor = Color.White.copy(alpha = 0.18f),
                        ),
                    )
                }

                if (lineConfig.enabled) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        LineDirectionMode.entries.forEach { mode ->
                            ControlPillChip(
                                label = mode.label,
                                selected = lineConfig.directionMode == mode,
                                accent = VisionCyan,
                                onClick = { onLineDirectionChange(mode) },
                                testTag = "chip_line_dir_${mode.name.lowercase()}",
                            )
                        }
                        Box(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 48.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(
                                    if (lineConfig.flipDirection) {
                                        VisionEmerald.copy(alpha = 0.24f)
                                    } else {
                                        Color.White.copy(alpha = 0.10f)
                                    }
                                )
                                .border(
                                    width = 1.dp,
                                    color = if (lineConfig.flipDirection) VisionEmerald else VisionBorderBright,
                                    shape = RoundedCornerShape(10.dp),
                                )
                                .clickable(onClick = onToggleLineFlip)
                                .padding(horizontal = 10.dp, vertical = 8.dp)
                                .testTag("btn_flip_line_direction"),
                            contentAlignment = Alignment.Center,
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(
                                    imageVector = VisionIcons.SwapHoriz,
                                    contentDescription = "Flip IN and OUT direction",
                                    tint = if (lineConfig.flipDirection) VisionEmerald else VisionCyan,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = if (lineConfig.flipDirection) "IN↔OUT Flipped" else "Flip IN↔OUT",
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = if (lineConfig.flipDirection) VisionEmerald else VisionTextPrimary,
                                )
                            }
                        }
                    }
                }
            }

            HorizontalDivider(color = Color.White.copy(alpha = 0.14f))

            // Zone Counting Toggle & Direction
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Zone Counting (${zoneConfig.name})",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = VisionAmber,
                        )
                        Text(
                            text = if (zoneConfig.enabled) {
                                "Drag 4 corner handles on viewport to adjust polygon"
                            } else {
                                "Zone overlay & occupancy disabled"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = VisionTextMuted,
                        )
                    }
                    Switch(
                        checked = zoneConfig.enabled,
                        onCheckedChange = onZoneEnabledChange,
                        modifier = Modifier.testTag("switch_zone_enabled"),
                        colors = SwitchDefaults.colors(
                            checkedThumbColor = Color.White,
                            checkedTrackColor = VisionAmber,
                            uncheckedThumbColor = VisionTextSecondary,
                            uncheckedTrackColor = Color.White.copy(alpha = 0.18f),
                        ),
                    )
                }

                if (zoneConfig.enabled) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        ZoneDirectionMode.entries.forEach { mode ->
                            ControlPillChip(
                                label = mode.label,
                                selected = zoneConfig.directionMode == mode,
                                accent = VisionAmber,
                                onClick = { onZoneDirectionChange(mode) },
                                testTag = "chip_zone_dir_${mode.name.lowercase()}",
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ControlPillChip(
    label: String,
    selected: Boolean,
    accent: Color,
    onClick: () -> Unit,
    testTag: String,
) {
    val bgColor = if (selected) accent.copy(alpha = 0.24f) else Color.White.copy(alpha = 0.09f)
    val borderColor = if (selected) accent else VisionBorderBright
    Box(
        modifier = Modifier
            .defaultMinSize(minHeight = 48.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor)
            .border(1.dp, borderColor, RoundedCornerShape(10.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 11.dp, vertical = 8.dp)
            .testTag(testTag),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium.copy(
                fontSize = 11.sp,
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
            ),
            color = if (selected) VisionTextPrimary else VisionTextSecondary,
            maxLines = 1,
        )
    }
}
