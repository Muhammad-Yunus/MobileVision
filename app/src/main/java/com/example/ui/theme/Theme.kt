package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

private val MobileVisionSlateGlassColorScheme = darkColorScheme(
    primary = VisionSkyButton,
    onPrimary = Color.White,
    primaryContainer = VisionCyanDeep,
    onPrimaryContainer = VisionTextPrimary,
    secondary = VisionCyan,
    onSecondary = Color(0xFF0F172A),
    secondaryContainer = VisionCyanDeep,
    onSecondaryContainer = VisionTextPrimary,
    tertiary = VisionEmerald,
    onTertiary = Color(0xFF0F172A),
    tertiaryContainer = VisionEmeraldDeep,
    onTertiaryContainer = VisionTextPrimary,
    error = VisionCoral,
    onError = Color.White,
    errorContainer = VisionCoralDeep,
    onErrorContainer = VisionTextPrimary,
    background = VisionBackground,
    onBackground = VisionTextPrimary,
    surface = VisionSurface,
    onSurface = VisionTextPrimary,
    surfaceVariant = VisionSurfaceElevated,
    onSurfaceVariant = VisionTextSecondary,
    outline = VisionBorder,
    outlineVariant = VisionBorderBright,
)

val VisionShapes = Shapes(
    extraSmall = RoundedCornerShape(6.dp),
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(14.dp),
    large = RoundedCornerShape(18.dp),
    extraLarge = RoundedCornerShape(24.dp),
)

@Composable
fun MobileVisionTheme(
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = MobileVisionSlateGlassColorScheme,
        typography = VisionTypography,
        shapes = VisionShapes,
        content = content,
    )
}
