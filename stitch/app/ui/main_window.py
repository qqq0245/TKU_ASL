from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.controllers.navigation_controller import NavigationController
from app.controllers.realtime_controller import RealtimeController
from app.controllers.video_controller import VideoController
from app.models.app_state import AppSettings, AppState, RecognitionResult
from app.services.inference_service import InferenceService
from app.services.profile_loader import (
    get_debug_profile_path,
    get_default_profile_path,
)
from app.ui.pages.history_page import HistoryPage
from app.ui.pages.home_page import HomePage
from app.ui.pages.realtime_page import RealtimePage
from app.ui.pages.settings_page import SettingsPage
from app.ui.pages.tutorials_page import TutorialsPage
from app.ui.pages.video_page import VideoPage
from app.ui.widgets.side_nav import SideNav
from app.ui.widgets.top_nav import TopNav


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SignLink AI")
        self.resize(1480, 900)
        self.setMinimumSize(1240, 760)
        self.state = AppState()

        # Inference service
        self.inference_service = InferenceService()

        self.navigation = NavigationController()
        self.video_controller = VideoController(service=self.inference_service)
        self.realtime_controller = RealtimeController(service=self.inference_service)
        self.page_aliases = {
            "home": "home",
            "video": "video",
            "realtime": "realtime",
            "history": "history",
            "tutorials": "tutorials",
            "settings": "settings",
            "identify": "home",
        }
        self._build_ui()
        self._wire_signals()
        self.settings_page.apply_settings(self.state.settings)
        self._apply_settings(self.state.settings)
        self._apply_page("home")

        # Load default profile (non-blocking — model loads lazily)
        self._load_profile("deploy")

    def _load_profile(self, profile_name: str) -> None:
        """Load inference model from the given profile name."""
        if profile_name == "debug":
            path = get_debug_profile_path()
        else:
            path = get_default_profile_path()
        ok, msg = self.inference_service.load_model(path)
        self.realtime_controller.set_service(self.inference_service)
        self.video_controller.set_service(self.inference_service)
        # Show load status in the top nav subtitle
        mode_tag = "Deploy" if profile_name != "debug" else "Debug"
        if ok:
            self.top_nav.set_model_status(f"模型就緒 | {mode_tag}")
        else:
            if self.inference_service.is_sentence_demo_ready():
                self.top_nav.set_model_status("Final29 句子模型就緒 | fusion constrained_demo")
            else:
                self.top_nav.set_model_status(f"模型未載入 ({mode_tag}) — {msg}")
        # Update realtime page mode indicator
        self.realtime_page.set_mode(self.inference_service.is_model_loaded())

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("MainCentralWidget")
        central.setAutoFillBackground(True)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.top_nav = TopNav()
        root.addWidget(self.top_nav)

        content_container = QWidget()
        content_container.setObjectName("ContentContainer")
        content_container.setAutoFillBackground(True)
        content_row = QHBoxLayout()
        content_row.setContentsMargins(0, 0, 0, 0)
        content_row.setSpacing(0)
        content_container.setLayout(content_row)
        root.addWidget(content_container, 1)
        self.side_nav = SideNav()
        self.side_nav.setMinimumWidth(170)
        self.side_nav.setMaximumWidth(210)
        self.side_nav.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        content_row.addWidget(self.side_nav)
        self.stack = QStackedWidget()
        self.stack.setObjectName("MainStack")
        content_row.addWidget(self.stack, 1)
        self.home_page = HomePage()
        self.video_page = VideoPage()
        self.realtime_page = RealtimePage()
        self.history_page = HistoryPage()
        self.tutorials_page = TutorialsPage()
        self.settings_page = SettingsPage()
        self.pages = {
            "home": self._wrap_page(self.home_page),
            "video": self._wrap_page(self.video_page),
            "realtime": self._wrap_page(self.realtime_page),
            "history": self._wrap_page(self.history_page),
            "tutorials": self._wrap_page(self.tutorials_page),
            "settings": self._wrap_page(self.settings_page),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)

    def _wrap_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("PageScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("PageScrollViewport")
        scroll.viewport().setAutoFillBackground(True)
        scroll.setWidget(page)
        return scroll

    def _wire_signals(self) -> None:
        self.top_nav.navigate_requested.connect(self.navigation.navigate)
        self.side_nav.navigate_requested.connect(self.navigation.navigate)
        self.navigation.page_changed.connect(self._apply_page)
        self.home_page.open_video_requested.connect(lambda: self.navigation.navigate("video"))
        self.home_page.open_realtime_requested.connect(lambda: self.navigation.navigate("realtime"))
        self.home_page.open_tutorials_requested.connect(lambda: self.navigation.navigate("tutorials"))
        self.video_page.video_selected.connect(self._on_video_selected)
        self.video_page.start_requested.connect(self._run_video_recognition)
        self.video_controller.video_selected.connect(self.video_page.set_selected_video)
        self.video_controller.result_ready.connect(self._on_video_result)
        self.video_controller.progress.connect(self._on_video_progress)
        self.video_controller.correction_result_ready.connect(self._on_correction_result)
        self.video_controller.correction_progress.connect(self._on_correction_progress)
        self.video_page.uncertainty_panel.selection_changed.connect(
            self.video_controller.apply_correction
        )
        self.realtime_page.start_requested.connect(self.realtime_controller.start)
        self.realtime_page.stop_requested.connect(self.realtime_controller.stop)
        self.realtime_controller.state_changed.connect(self.realtime_page.update_state)
        self.top_nav.developer_mode_toggled.connect(self._toggle_developer_mode)
        self.settings_page.settings_changed.connect(self._apply_settings)

    def _apply_page(self, page_name: str) -> None:
        normalized_page = self.page_aliases.get(page_name)
        if normalized_page is None:
            normalized_page = "home"
        self.state.current_page = normalized_page
        self.stack.setCurrentWidget(self.pages[normalized_page])
        self.top_nav.set_active_page(normalized_page)
        self.side_nav.set_active_page(normalized_page)

    def _on_video_selected(self, path: str) -> None:
        self.state.selected_video_path = path
        self.video_controller.select_video(path)

    def _run_video_recognition(self, options: dict) -> None:
        if not self.state.selected_video_path:
            return
        self.video_page.set_progress("正在準備辨識⋯")
        self.video_controller.run_recognition(
            self.state.selected_video_path,
            model_name=str(options.get("model_name", "fusion")),
            decode_mode=str(options.get("decode_mode", "constrained_demo")),
            allow_fallback=bool(options.get("allow_fallback", True)),
            enable_llm=bool(options.get("enable_llm", True)),
        )

    def _on_video_progress(self, msg: str) -> None:
        self.video_page.set_progress(msg)

    def _on_video_result(self, result: RecognitionResult) -> None:
        self.state.video_result = result
        self.video_page.update_result(result)

    def _on_correction_progress(self, msg: str) -> None:
        self.video_page.set_correction_progress(msg)

    def _on_correction_result(self, result: RecognitionResult) -> None:
        self.state.video_result = result
        self.video_page.update_result(result)

    def _toggle_developer_mode(self) -> None:
        new_dev = not self.state.settings.developer_mode
        settings = AppSettings(
            camera_name=self.state.settings.camera_name,
            show_skeleton=self.state.settings.show_skeleton,
            show_candidates=self.state.settings.show_candidates,
            developer_mode=new_dev,
            profile_name="debug" if new_dev else "deploy",
        )
        self._apply_settings(settings)
        self.settings_page.apply_settings(settings)

    def _apply_settings(self, settings: AppSettings) -> None:
        old_profile = self.state.settings.profile_name
        self.state.settings = AppSettings(
            camera_name=settings.camera_name,
            show_skeleton=settings.show_skeleton,
            show_candidates=settings.show_candidates,
            developer_mode=settings.developer_mode,
            profile_name=settings.profile_name,
        )
        self.realtime_page.camera_preview.set_show_skeleton(settings.show_skeleton)
        self.realtime_page.candidates.setVisible(settings.show_candidates)
        self.top_nav.set_developer_mode(settings.developer_mode)

        # Developer mode shows/hides debug panels
        self.video_page.detail_panel.setVisible(settings.developer_mode)
        self.realtime_page.detail_panel.setVisible(settings.developer_mode)

        # Reload model if profile changed
        if settings.profile_name != old_profile:
            self._load_profile(settings.profile_name)
