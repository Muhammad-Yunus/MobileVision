package com.example

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.example.model.VisionTaskMode
import com.example.ui.VisionViewModel
import com.example.ui.components.VisionBottomNavBar
import com.example.ui.components.VisionTab
import com.example.ui.screens.AnalyticsScreen
import com.example.ui.screens.CameraVisionScreen
import com.example.ui.screens.HomeScreen
import com.example.ui.screens.ModelsScreen
import com.example.ui.screens.SettingsScreen
import com.example.ui.theme.MobileVisionTheme
import com.example.ui.theme.VisionCyan
import com.example.ui.theme.VisionSurfaceGlassStrong
import com.example.ui.theme.VisionTextPrimary
import kotlinx.serialization.Serializable

@Serializable
data object HomeRoute

@Serializable
data object ModelsRoute

@Serializable
data object CameraRoute

@Serializable
data object AnalyticsRoute

@Serializable
data object SettingsRoute

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        setContent {
            MobileVisionTheme {
                MobileVisionApp()
            }
        }
    }
}

@Composable
fun MobileVisionApp(
    viewModel: VisionViewModel = viewModel(),
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.statusBannerMessage) {
        val msg = state.statusBannerMessage
        if (!msg.isNullOrBlank()) {
            snackbarHostState.showSnackbar(msg)
            viewModel.clearStatusBanner()
        }
    }

    val currentRoute = backStackEntry?.destination?.route
    val selectedTab = when {
        currentRoute?.contains("ModelsRoute") == true -> VisionTab.MODELS
        currentRoute?.contains("CameraRoute") == true -> VisionTab.CAMERA
        currentRoute?.contains("AnalyticsRoute") == true -> VisionTab.ANALYTICS
        currentRoute?.contains("SettingsRoute") == true -> VisionTab.SETTINGS
        else -> VisionTab.HOME
    }

    LaunchedEffect(selectedTab) {
        viewModel.setAnalyticsPreviewEnabled(selectedTab == VisionTab.ANALYTICS)
    }

    fun navigateToTab(tab: VisionTab) {
        val destination: Any = when (tab) {
            VisionTab.HOME -> HomeRoute
            VisionTab.MODELS -> ModelsRoute
            VisionTab.CAMERA -> CameraRoute
            VisionTab.ANALYTICS -> AnalyticsRoute
            VisionTab.SETTINGS -> SettingsRoute
        }
        navController.navigate(destination) {
            popUpTo(navController.graph.findStartDestination().id) {
                saveState = true
            }
            launchSingleTop = true
            restoreState = true
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        NavHost(
            navController = navController,
            startDestination = HomeRoute,
            modifier = Modifier.fillMaxSize(),
        ) {
            composable<HomeRoute> {
                HomeScreen(
                    state = state,
                    overlayState = viewModel.overlayState,
                    onOpenModels = { navigateToTab(VisionTab.MODELS) },
                    onLaunchLiveCamera = {
                        viewModel.switchToLiveCamera()
                        navigateToTab(VisionTab.CAMERA)
                    },
                    onPickStaticImage = { uri ->
                        viewModel.selectStaticImage(uri)
                        navigateToTab(VisionTab.CAMERA)
                    },
                    onOpenAnalytics = { navigateToTab(VisionTab.ANALYTICS) },
                    onOpenFaceGallery = {
                        viewModel.setTaskMode(VisionTaskMode.FACE_RECOGNITION)
                        viewModel.toggleFaceGallerySheet(true)
                        navigateToTab(VisionTab.CAMERA)
                    },
                    onOpenSettings = { navigateToTab(VisionTab.SETTINGS) },
                )
            }

            composable<ModelsRoute> {
                ModelsScreen(
                    state = state,
                    modelsDirectoryPath = viewModel.modelsDirectoryPath,
                    onHotSwapModel = viewModel::hotSwapToModel,
                    onImportOnnxUri = viewModel::importOnnxModel,
                    onImportManifestUri = viewModel::importManifestOrLabels,
                    onSelectLiveCamera = {
                        viewModel.switchToLiveCamera()
                        navigateToTab(VisionTab.CAMERA)
                    },
                    onSelectStaticImageUri = { uri ->
                        viewModel.selectStaticImage(uri)
                        navigateToTab(VisionTab.CAMERA)
                    },
                    onSaveColabUrl = viewModel::updateColabNotebookUrl,
                    onColabLaunchError = viewModel::notifyStatusMessage,
                )
            }

            composable<CameraRoute> {
                CameraVisionScreen(
                    state = state,
                    overlayState = viewModel.overlayState,
                    onCameraImage = viewModel::submitCameraFrame,
                    onCameraError = {},
                    onConfidenceChange = viewModel::updateConfidenceThreshold,
                    onTaskModeChange = viewModel::setTaskMode,
                    onSwitchToLiveCamera = viewModel::switchToLiveCamera,
                    onPickStaticImage = viewModel::selectStaticImage,
                    onToggleFaceGallery = viewModel::toggleFaceGallerySheet,
                    onEnrollFaceFromCurrent = viewModel::enrollFaceFromCurrentViewport,
                    onEnrollFaceFromUri = viewModel::enrollFaceFromPhotoUri,
                    onRemoveFace = viewModel::removeEnrolledFace,
                    onDragZoneVertex = viewModel::updateZoneVertex,
                    onDragLineEndpoint = viewModel::updateLineEndpoint,
                    onToggleLineZoneSheet = viewModel::toggleCameraLineZoneSheet,
                    onSelectCountingPreset = viewModel::selectCountingPreset,
                    onLineEnabledChange = viewModel::setLineEnabled,
                    onZoneEnabledChange = viewModel::setZoneEnabled,
                    onLineDirectionChange = viewModel::updateLineDirectionMode,
                    onToggleLineFlip = viewModel::toggleLineFlipDirection,
                    onZoneDirectionChange = viewModel::updateZoneDirectionMode,
                    onResetLineZoneGeometry = viewModel::resetAnalyticsAndGeometry,
                )
            }

            composable<AnalyticsRoute> {
                AnalyticsScreen(
                    state = state,
                    overlayState = viewModel.overlayState,
                    onCameraImage = viewModel::submitCameraFrame,
                    onCameraError = {},
                    onDragZoneVertex = viewModel::updateZoneVertex,
                    onDragLineEndpoint = viewModel::updateLineEndpoint,
                    onToggleLineZoneSheet = viewModel::toggleAnalyticsLineZoneSheet,
                    onSelectCountingPreset = viewModel::selectCountingPreset,
                    onLineEnabledChange = viewModel::setLineEnabled,
                    onZoneEnabledChange = viewModel::setZoneEnabled,
                    onLineDirectionChange = viewModel::updateLineDirectionMode,
                    onToggleLineFlip = viewModel::toggleLineFlipDirection,
                    onZoneDirectionChange = viewModel::updateZoneDirectionMode,
                    onResetAnalytics = viewModel::resetAnalyticsAndGeometry,
                    onPickStaticImage = viewModel::selectStaticImage,
                )
            }

            composable<SettingsRoute> {
                SettingsScreen(
                    state = state,
                    modelsDirectoryPath = viewModel.modelsDirectoryPath,
                    onExecutionProviderChange = viewModel::updateExecutionProvider,
                    onThreadsChange = viewModel::updateNumThreads,
                    onConfidenceChange = viewModel::updateConfidenceThreshold,
                    onIouChange = viewModel::updateIouThreshold,
                    onResolutionChange = viewModel::setTargetResolution,
                    onToggleFrontCamera = viewModel::toggleFrontCamera,
                    onToggleTrajectories = viewModel::toggleTrajectories,
                    onResetZoneAndCounters = viewModel::resetAnalyticsAndGeometry,
                    onClearFaceGallery = viewModel::clearAllEnrolledFaces,
                )
            }
        }

        // Snackbar floating cleanly above the glass bottom navigation pill
        SnackbarHost(
            hostState = snackbarHostState,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(bottom = 90.dp, start = 16.dp, end = 16.dp),
        ) { data ->
            Snackbar(
                snackbarData = data,
                containerColor = VisionSurfaceGlassStrong,
                contentColor = VisionTextPrimary,
                actionColor = VisionCyan,
            )
        }

        // Top status bar spacer only for edge-to-edge clarity is handled inside each screen;
        // Floating iOS frosted-glass bottom navigation capsule sits over full-bleed content
        VisionBottomNavBar(
            selectedTab = selectedTab,
            onSelectTab = ::navigateToTab,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .windowInsetsPadding(WindowInsets(0, 0, 0, 0)),
        )
    }
}
