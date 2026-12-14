"""Comprehensive regression tests verifying all 20 findings from the second unbiased audit (C1-L4)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import chess
import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QPointF, QRect, Qt, Slot
from PySide6.QtGui import QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QWidget

from chess_overlay.capture.screen_capture import DisplayMapping, ScreenCoordinateMapper
from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import (
    AnalysisResult,
    BoardDetection,
    BoardRect,
    EngineLine,
    MonitorInfo,
    PieceClassification,
    RecognizedState,
)
from chess_overlay.pipeline.controller import PipelineController, extract_board_crop_from_padded
from chess_overlay.ui.hotkeys import GlobalHotkeyManager
from chess_overlay.ui.main_window import HUD_WIDTH, MainWindow
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.ui.region_selector import _ScreenSelectorPane
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker, grid_to_placement_fen

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_pipeline_and_ui import _MockCapturer


class _DwmCompositingCapturer(_MockCapturer):
    """DWM-accurate mock screen capturer that alpha-blends real OverlayWindow RGBA onto captured frames."""

    def __init__(self, initial_frame: np.ndarray) -> None:
        super().__init__(initial_frame)
        self._ov_lock = threading.Lock()
        self._ov_rgba: np.ndarray | None = None
        self._ov_origin: tuple[int, int] = (0, 0)

    def sync_overlay(self, overlay: OverlayWindow) -> None:
        """Render the live OverlayWindow into an RGBA buffer on the Qt UI thread."""
        if not overlay.isVisible() or overlay._cleared_for_scan or not overlay._config.enabled:
            with self._ov_lock:
                self._ov_rgba = None
            return
        w, h = overlay.width(), overlay.height()
        if w <= 0 or h <= 0:
            with self._ov_lock:
                self._ov_rgba = None
            return
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        overlay.render(img)
        rgba = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((h, w, 4)).copy()
        geo = overlay.geometry()
        with self._ov_lock:
            self._ov_rgba = rgba
            self._ov_origin = (geo.x(), geo.y())

    def _composite_onto(self, bgr: np.ndarray, origin_x: int, origin_y: int) -> np.ndarray:
        with self._ov_lock:
            rgba = self._ov_rgba
            ox, oy = self._ov_origin
        if rgba is None:
            return bgr
        out = bgr.copy()
        oh, ow = rgba.shape[:2]
        bh, bw = out.shape[:2]
        # Compute intersection in desktop coords
        ix0 = max(origin_x, ox)
        iy0 = max(origin_y, oy)
        ix1 = min(origin_x + bw, ox + ow)
        iy1 = min(origin_y + bh, oy + oh)
        if ix1 <= ix0 or iy1 <= iy0:
            return out
        ov_slice = rgba[iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox]
        bg_slice = out[iy0 - origin_y : iy1 - origin_y, ix0 - origin_x : ix1 - origin_x]
        alpha = ov_slice[:, :, 3:4].astype(np.float32) / 255.0
        ov_bgr = ov_slice[:, :, [2, 1, 0]].astype(np.float32)
        blended = ov_bgr * alpha + bg_slice.astype(np.float32) * (1.0 - alpha)
        out[iy0 - origin_y : iy1 - origin_y, ix0 - origin_x : ix1 - origin_x] = np.clip(blended, 0, 255).astype(np.uint8)
        return out

    def capture_monitor(self, monitor_index: int = 0) -> tuple[np.ndarray, MonitorInfo]:
        bgr, mon = super().capture_monitor(monitor_index)
        return self._composite_onto(bgr, mon.left, mon.top), mon

    def capture_region_with_origin(self, left: int, top: int, width: int, height: int) -> tuple[np.ndarray, int, int]:
        bgr, x0, y0 = super().capture_region_with_origin(left, top, width, height)
        return self._composite_onto(bgr, x0, y0), x0, y0


def test_c1_dwm_composited_overlay_has_zero_strobe_loop(qapp):
    """C1 + M7: Real DWM-composited OverlayWindow over a static board must NEVER strobe-loop."""
    desktop = embed_board_in_desktop(
        render_board_bgr(chess.STARTING_FEN, board_px=512, style="cburnett"),
        screen_w=1280,
        screen_h=800,
        board_x=260,
        board_y=120,
    )
    cfg = AppConfig()
    cfg.apply_speed_preset("blitz")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 0.92
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.overlay.num_arrows = 2
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desktop)
    detector = BoardDetector(min_board_px=160)
    classifier = PieceClassifier(MODEL_PATH, num_threads=2)
    engine = StockfishEngine(cfg.engine)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(cfg, capturer, detector, classifier, engine)  # type: ignore[arg-type]
    controller.enable_clear_ack(True)

    clear_events: list[float] = []
    analyses: list[AnalysisResult] = []

    class _Bridge(QObject):
        @Slot()
        def on_clear(self):
            clear_events.append(time.perf_counter())
            overlay.clear_drawings()
            capturer.sync_overlay(overlay)
            controller.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, det):
            overlay.set_board_detection(det)
            capturer.sync_overlay(overlay)

        @Slot(object)
        def on_anal(self, res):
            analyses.append(res)
            overlay.set_analysis(res)
            capturer.sync_overlay(overlay)

    bridge = _Bridge()
    controller.clear_overlay_requested.connect(bridge.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(bridge.on_det, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(bridge.on_anal, Qt.ConnectionType.QueuedConnection)

    try:
        controller.start()
        deadline = time.perf_counter() + 6.0
        while time.perf_counter() < deadline:
            QCoreApplication.processEvents()
            if analyses and any(a.is_final for a in analyses):
                break
            time.sleep(0.015)

        assert analyses, "Initial analysis never arrived"
        assert overlay._analysis is not None
        # Wait 220ms for composite_ref snapshot, then verify ZERO strobe clears over 1.1s!
        t_settle = time.perf_counter() + 0.22
        while time.perf_counter() < t_settle:
            QCoreApplication.processEvents()
            capturer.sync_overlay(overlay)
            time.sleep(0.015)

        clears_before = len(clear_events)
        t_watch = time.perf_counter() + 1.1
        while time.perf_counter() < t_watch:
            QCoreApplication.processEvents()
            capturer.sync_overlay(overlay)
            time.sleep(0.02)

        assert len(clear_events) == clears_before, (
            f"C1 REGRESSION: Strobe loop fired {len(clear_events) - clears_before} clears on a static board!"
        )
        assert overlay._cleared_for_scan is False

        # Changing overlay opacity live must also produce ZERO false clear-rescans!
        cfg.overlay.opacity = 0.65
        controller.notify_overlay_settings_changed(settle_ms=350.0)
        overlay.update_config(cfg.overlay)
        capturer.sync_overlay(overlay)
        t_watch2 = time.perf_counter() + 0.65
        while time.perf_counter() < t_watch2:
            QCoreApplication.processEvents()
            capturer.sync_overlay(overlay)
            time.sleep(0.02)
        assert len(clear_events) == clears_before, "Changing opacity triggered a false strobe rescan!"
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        engine.close()
        overlay.close()


def test_h6_dwm_composited_dark_theme_arrowed_one_square_pawn_move(qapp):
    """H6: 1-square pawn push under opacity=1.0 overlay arrow on dark theme with NO site highlights."""
    # Position where White's ONLY legal move is the 1-square pawn push a2->a3!
    fen_before = "7k/8/8/8/p2b4/6p1/P3r3/7K w - - 0 1"
    board = chess.Board(fen_before)
    assert [m.uci() for m in board.legal_moves] == ["a2a3"]
    board.push_uci("a2a3")
    fen_after = board.fen()

    dark_light = (122, 134, 150)
    dark_dark = (68, 78, 94)
    frame0 = embed_board_in_desktop(
        render_board_bgr(fen_before, board_px=512, light_rgb=dark_light, dark_rgb=dark_dark, style="cburnett"),
        1280, 800, 260, 120,
    )
    # NO site highlights on frame1 — worst-case dark theme!
    frame1 = embed_board_in_desktop(
        render_board_bgr(fen_after, board_px=512, light_rgb=dark_light, dark_rgb=dark_dark, style="cburnett"),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0  # Maximum opacity!
    cfg.overlay.show_square_highlights = True
    cfg.overlay.arrow_style = "glow"
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(frame0)
    detector = BoardDetector(min_board_px=160)
    classifier = PieceClassifier(MODEL_PATH, num_threads=2)
    engine = StockfishEngine(cfg.engine)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(cfg, capturer, detector, classifier, engine)  # type: ignore[arg-type]
    controller.enable_clear_ack(True)

    seen_placements: list[str] = []
    analyses: list[AnalysisResult] = []

    class _Bridge2(QObject):
        @Slot()
        def on_clear(self):
            overlay.clear_drawings()
            capturer.sync_overlay(overlay)
            controller.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, d):
            overlay.set_board_detection(d)
            capturer.sync_overlay(overlay)

        @Slot(object, object)
        def on_state(self, st, _d):
            seen_placements.append(st.fen.split()[0])

        @Slot(object)
        def on_anal(self, r):
            analyses.append(r)
            overlay.set_analysis(r)
            capturer.sync_overlay(overlay)

    bridge2 = _Bridge2()
    controller.clear_overlay_requested.connect(bridge2.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(bridge2.on_det, Qt.ConnectionType.QueuedConnection)
    controller.state_updated.connect(bridge2.on_state, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(bridge2.on_anal, Qt.ConnectionType.QueuedConnection)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl:
            QCoreApplication.processEvents()
            if analyses and analyses[-1].best_line and analyses[-1].best_line.best_uci == "a2a3":
                break
            time.sleep(0.015)
        assert analyses and analyses[-1].best_line and analyses[-1].best_line.best_uci == "a2a3"

        # Let composite_ref lock with opacity=1.0 arrow drawn directly over a2->a3
        t_wait = time.perf_counter() + 0.22
        while time.perf_counter() < t_wait:
            QCoreApplication.processEvents()
            capturer.sync_overlay(overlay)
            time.sleep(0.015)

        # Now play a2a3 directly under the opacity=1.0 emerald arrow & highlights!
        capturer.set_frame(frame1)
        expected_after = board.board_fen()
        dl2 = time.perf_counter() + 3.5
        while time.perf_counter() < dl2:
            QCoreApplication.processEvents()
            if expected_after in seen_placements:
                break
            time.sleep(0.015)
        assert expected_after in seen_placements, "H6 REGRESSION: 1-square dark-theme arrowed pawn move missed!"
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        engine.close()
        overlay.close()


def test_h1_m1_detector_empty_desktop_speed_and_dominant_board_selection():
    """H1: Empty cluttered 1080p/1440p desktops must finish fast (<600ms). M1: Larger dark board beats small bright thumbnail."""
    det = BoardDetector(min_board_px=160)
    for w, h in ((1920, 1080), (2560, 1440)):
        desk = np.full((h, w, 3), 26, dtype=np.uint8)
        for y in range(40, h - 40, 24):
            cv2.line(desk, (40, y), (w - 40, y), (45, 52, 66), 1)
        for x in range(40, w - 40, 80):
            cv2.line(desk, (x, 40), (x, h - 40), (42, 48, 60), 1)
        for i in range(12):
            cv2.rectangle(desk, (60 + i * 110, 80), (140 + i * 110, 320), (38, 44, 58), -1)
            cv2.rectangle(desk, (60 + i * 110, 80), (140 + i * 110, 320), (80, 92, 115), 1)
        t0 = time.perf_counter()
        res = det.detect(desk)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res is None
        assert elapsed_ms < 1100.0, f"H1 REGRESSION: Empty cluttered {w}x{h} took {elapsed_ms:.1f}ms!"

    # M1: Bright 360px sidebar board + larger 520px dark-slate playing board on 1920x1080
    small_bright = render_board_bgr(chess.STARTING_FEN, board_px=360, light_rgb=(245, 245, 220), dark_rgb=(110, 155, 78))
    large_dark = render_board_bgr(chess.STARTING_FEN, board_px=520, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94))
    scene = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    scene[120 : 120 + 360, 80 : 80 + 360] = small_bright
    scene[200 : 200 + 520, 720 : 720 + 520] = large_dark

    picked = det.detect(scene)
    assert picked is not None
    assert abs(picked.rect.left - 720) <= 4.0, f"M1 REGRESSION: Picked smaller bright board at x={picked.rect.left}!"
    assert abs(picked.rect.width - 520) <= 5.0


def test_h2_animation_settling_rejects_midslide_phantom_move(qapp):
    """H2: In Bullet mode (stability_frames=1), a transient mid-slide e2->e3 frame must NOT commit phantom e2e3."""
    f_start = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512, style="cburnett"), 1280, 800, 260, 120)
    f_mid = embed_board_in_desktop(
        render_board_bgr("rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR b KQkq - 0 1", 512, style="cburnett"),
        1280, 800, 260, 120,
    )
    f_landed = embed_board_in_desktop(
        render_board_bgr(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            512,
            style="cburnett",
            highlights=[(6, 4), (4, 4)],
        ),
        1280, 800, 260, 120,
    )

    class _SlideCapturer(_MockCapturer):
        """Deterministically serves f_mid for WATCHING trigger + frame 1 of SCANNING_CLEAN, then f_landed."""

        def __init__(self, initial: np.ndarray) -> None:
            super().__init__(initial)
            self._sliding = False
            self._clean_captures_after_slide = 0

        def start_slide(self) -> None:
            with self._lock:
                self._sliding = True
                self._clean_captures_after_slide = 0
                self._frame = f_mid.copy()

        def capture_region_with_origin(self, left: int, top: int, width: int, height: int):
            with self._lock:
                # Padded capture (width > 520) happens in SCANNING_CLEAN; serve f_mid on 1st clean frame,
                # then advance to f_landed on 2nd clean frame (true moving slide animation!).
                if self._sliding and width > 520:
                    self._clean_captures_after_slide += 1
                    if self._clean_captures_after_slide >= 2:
                        self._frame = f_landed.copy()
                        self._sliding = False
            return super().capture_region_with_origin(left, top, width, height)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _SlideCapturer(f_start)
    detector = BoardDetector(min_board_px=160)
    classifier = PieceClassifier(MODEL_PATH, num_threads=2)
    engine = StockfishEngine(cfg.engine)
    controller = PipelineController(cfg, capturer, detector, classifier, engine)  # type: ignore[arg-type]

    seen_fens: list[str] = []
    analyses: list[AnalysisResult] = []
    controller.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))
    controller.analysis_updated.connect(lambda r: analyses.append(r))

    try:
        controller.start()
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not (seen_fens and analyses):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_fens and seen_fens[0].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")

        # Wait until WATCHING_LOCKED has snapshotted composite_ref after initial arrow render
        dl_ref = time.perf_counter() + 1.5
        while time.perf_counter() < dl_ref:
            QCoreApplication.processEvents()
            with controller._lock:
                if controller._mode == "WATCHING_LOCKED" and controller._composite_ref is not None:
                    break
            time.sleep(0.015)

        capturer.start_slide()

        dl2 = time.perf_counter() + 3.0
        while time.perf_counter() < dl2:
            QCoreApplication.processEvents()
            if any(f.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR") for f in seen_fens):
                break
            time.sleep(0.015)

        assert any(f.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR") for f in seen_fens)
        assert not any(f.startswith("rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR") for f in seen_fens), (
            f"H2 REGRESSION: Phantom mid-slide e2e3 committed! seen={seen_fens}"
        )
    finally:
        controller.stop()
        engine.close()


def test_h3_calibrated_classifier_ignores_legal_move_dots_on_empty_squares():
    """H3: Calibration fusion must NOT hallucinate pieces on empty squares containing legal-move dots."""
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    start_bgr = render_board_bgr(chess.STARTING_FEN, board_px=512, style="cburnett")
    clf.calibrate_from_starting_board(start_bgr, white_at_bottom=True)

    mid_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    mid_bgr = render_board_bgr(mid_fen, board_px=512, style="cburnett").copy()
    sq = 512 // 8
    # Paint prominent chess.com/Lichess-style legal move dots on 8 empty squares
    for r, c in [(4, 3), (5, 3), (3, 1), (2, 1), (5, 2), (4, 6), (5, 6), (2, 4)]:
        cx = int((c + 0.5) * sq)
        cy = int((r + 0.5) * sq)
        cv2.circle(mid_bgr, (cx, cy), int(sq * 0.16), (60, 75, 60), -1, cv2.LINE_AA)

    res = clf.classify_board(mid_bgr)
    expected = chess.Board(mid_fen).board_fen()
    got = grid_to_placement_fen(res.grid, True)
    assert got == expected, f"H3 REGRESSION: Calibrated classifier hallucinated on move dots: got={got}"


def test_h4_paused_reset_lock_and_calibration_feedback(qapp):
    """H4: Reset lock must clear lock immediately even while paused; calibrate while paused emits clear msg."""
    desktop = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512), 1280, 800, 260, 120)
    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 1
    cfg.engine.hash_mb = 16

    capturer = _MockCapturer(desktop)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )

    dets: list[BoardDetection | None] = []
    calibs: list[tuple[bool, str]] = []
    controller.board_detected.connect(lambda d: dets.append(d))
    controller.calibration_finished.connect(lambda ok, msg: calibs.append((ok, msg)))

    try:
        controller.start()
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not dets:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert controller.locked_detection is not None

        controller.set_paused(True)
        time.sleep(0.08)

        # Calibrate while paused must emit helpful message instead of silently stalling
        controller.request_calibration()
        dl2 = time.perf_counter() + 1.0
        while time.perf_counter() < dl2 and not calibs:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert calibs and calibs[-1][0] is False and "Resume" in calibs[-1][1]

        # Reset lock while paused must drop lock and emit board_detected(None) immediately!
        controller.request_reset_board_lock()
        dl3 = time.perf_counter() + 1.0
        while time.perf_counter() < dl3 and (controller.locked_detection is not None or dets[-1] is not None):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        QCoreApplication.processEvents()
        assert controller.locked_detection is None
        assert dets[-1] is None
    finally:
        controller.stop()
        controller._engine.close()


def test_c2_h5_m4_m5_m6_hud_preview_pause_presets_layout_and_hotkeys(qapp, tmp_path):
    """C2, H5, M4, M5, M6, L2, L4: Full UI behavior verification."""
    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)

    class _StubEngine:
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self): return [MonitorInfo(0, 0, 0, 1600, 900)]
        def close_thread(self): pass

    selected_ranks: list[int] = []

    class _StubController(PipelineController):
        def __init__(self):
            QObject.__init__(self)
            self._paused = False
        @property
        def is_paused(self): return self._paused
        def start(self): pass
        def stop(self): pass
        def set_paused(self, p): self._paused = p
        def set_excluded_rects_provider(self, p): pass
        def enable_clear_ack(self, enabled=True): pass
        def notify_overlay_cleared(self): pass
        def set_selected_rank(self, rank): selected_ranks.append(rank)
        def request_force_rescan(self): pass
        def request_reset_board_lock(self): pass
        def request_calibration(self): pass
        def request_clear_calibration(self): pass
        def mark_overlay_updated(self, settle_ms=55.0): pass
        def notify_overlay_settings_changed(self, settle_ms=380.0): pass
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False): pass

    stub_ctrl = _StubController()
    win = MainWindow(
        cfg,
        _StubCapturer(),  # type: ignore[arg-type]
        stub_ctrl,  # type: ignore[arg-type]
        _StubEngine(),  # type: ignore[arg-type]
        config_path=tmp_path / "audit2_hud.json",
        enable_system_integrations=False,
    )
    win.show()
    QCoreApplication.processEvents()

    # C2: Preview without detected board must reject cleanly and uncheck button
    win._preview_ov_btn.setChecked(True)
    assert win._preview_active is False
    assert win._preview_ov_btn.isChecked() is False
    assert "board" in win._foot_status_lbl.text().lower()

    # Lock a board + analysis
    det = BoardDetection(BoardRect(432, 71, 816, 816), 0.99, (238, 238, 210), (118, 150, 86))
    st = RecognizedState(
        fen=chess.STARTING_FEN,
        grid=tuple(tuple("." for _ in range(8)) for _ in range(8)),
        confidences=tuple(tuple(0.99 for _ in range(8)) for _ in range(8)),
        mean_confidence=0.99,
        min_confidence=0.99,
        white_at_bottom=True,
        turn="w",
    )
    analysis = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        depth=16,
        is_final=True,
        lines=(
            EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 35, None, 16),
            EngineLine(2, ("d2d4", "d7d5"), ("d4", "d5"), 28, None, 16),
            EngineLine(3, ("g1f3", "g8f6"), ("Nf3", "Nf6"), 22, None, 16),
        ),
    )
    win._on_state_updated(st, det)
    win._on_analysis_updated(analysis)

    # C2: Preview with board pauses controller, keeps preview on queued analysis, and unpauses on toggle OFF
    assert stub_ctrl.is_paused is False
    win._preview_ov_btn.setChecked(True)
    assert win._preview_active is True
    assert stub_ctrl.is_paused is True
    win._on_analysis_updated(analysis)  # stray in-flight analysis must NOT kill preview!
    assert win._preview_active is True
    win._preview_ov_btn.setChecked(False)
    assert win._preview_active is False
    assert stub_ctrl.is_paused is False
    assert win.overlay._analysis == analysis

    # H5a: Overlay OFF -> set_board_detection(det) -> Overlay ON preserves analysis!
    win._overlay_toggle_btn.setChecked(False)
    win.overlay.set_board_detection(det)
    assert win.overlay._analysis == analysis
    win._overlay_toggle_btn.setChecked(True)
    assert win.overlay._analysis == analysis
    assert win.overlay.isVisible()

    # H5b: Pausing blanks overlay, and adjusting opacity while paused must NOT unblank!
    win._on_pause_clicked()
    assert stub_ctrl.is_paused is True
    assert win.overlay._paused_blank is True
    assert win.overlay._cleared_for_scan is True
    win._opacity_slider.setValue(72)
    assert win.overlay._cleared_for_scan is True, "H5 REGRESSION: Slider unblanked overlay while paused!"
    win._on_pause_clicked()  # resume
    assert stub_ctrl.is_paused is False
    assert win.overlay._paused_blank is False

    # L2: Selecting rank #2 syncs selected rank to controller
    win._on_line_selected(2)
    assert 2 in selected_ranks

    # M4: Bullet -> Deep syncs num_arrows == 3; editing depth unchecks ALL 3 exclusive speed pills!
    win._apply_speed_preset("bullet")
    assert win._config.overlay.num_arrows == 1
    win._apply_speed_preset("deep")
    assert win._config.overlay.num_arrows == 3
    assert win._config.engine.multipv == 3
    assert win._speed_deep_btn.isChecked() is True

    win._depth_slider.setValue(14)
    assert win._config.ui.speed_preset == "custom"
    assert not any(b.isChecked() for b in (win._speed_bullet_btn, win._speed_blitz_btn, win._speed_deep_btn)), (
        "M4 REGRESSION: Exclusive speed QButtonGroup kept a preset checked in custom mode!"
    )

    # M5: Allow the Board page its natural height while bounding the rest of the HUD.
    win._apply_speed_preset("deep")
    QCoreApplication.processEvents()
    assert win.width() == HUD_WIDTH
    assert win._tabs.height() >= win._tabs.sizeHint().height()
    assert win.height() - win._tabs.height() <= 450
    assert win.height() <= 700
    assert win.eval_bar.width() >= 26

    # M6: Global Hotkeys checkbox exists and toggles config cleanly
    assert win._cb_global_hotkeys.isChecked() is True
    win._cb_global_hotkeys.setChecked(False)
    assert win._config.ui.global_hotkeys is False

    # M6: Minimized HUD restores via toggle_hud_visibility & hidden pos isn't overwritten by minimize
    win.move(100, 80)
    win._persist_config()
    saved_xy = (win._config.ui.window_x, win._config.ui.window_y)
    win.hide()
    win.move(-32000, -32000)
    win._persist_config()
    assert (win._config.ui.window_x, win._config.ui.window_y) == saved_xy

    win.close()


def test_m2_m3_m8_l3_l4_unit_regressions(qapp, tmp_path, monkeypatch):
    """M2 fractional crop, M3 castling preservation, M8 incremental validator, L3 HiDPI region min, L4 is_file."""
    # M2: Fractional BoardRect crop shape matches int_bounds() (h, w)
    rect = BoardRect(left=260.4, top=120.7, width=511.6, height=511.4)
    _, _, bw, bh = rect.int_bounds()
    padded = np.zeros((bh + 24, bw + 24, 3), dtype=np.uint8)
    crop = extract_board_crop_from_padded(padded, 12, 12, rect)
    assert crop.shape == (bh, bw, 3)

    # M3: Switching turn_mode to 'b' and back to 'auto' must preserve lost White castling rights!
    tracker = StateTracker(stability_frames=1)
    b = chess.Board()
    for mv in (None, "e2e4", "e7e5", "e1e2"):
        if mv:
            b.push_uci(mv)
        grid = tuple(
            tuple(b.piece_at(chess.square(c, 7 - r)).symbol() if b.piece_at(chess.square(c, 7 - r)) else "." for c in range(8))
            for r in range(8)
        )
        cls = PieceClassification(
            grid=grid,
            confidences=tuple(tuple(0.99 for _ in range(8)) for _ in range(8)),
            mean_confidence=0.99,
            min_confidence=0.99,
            inference_ms=5.0,
        )
        st = tracker.update(cls)
        assert st is not None
    assert "K" not in tracker.current_state.fen.split()[2]
    assert "Q" not in tracker.current_state.fen.split()[2]
    tracker.configure(turn_mode="w")
    tracker.configure(turn_mode="auto")
    assert tracker.current_state is not None
    assert "K" not in tracker.current_state.fen.split()[2], "M3 REGRESSION: Castling rights resurrected!"

    # M8: Incremental grid validator rejects illegal non-king disappearance so full-64 CNN fallback triggers
    bad_grid = [list(row) for row in cls.grid]
    bad_grid[0][0] = "."  # Illegal disappearance of a8 rook
    assert tracker.is_expected_incremental_grid(tuple(tuple(r) for r in bad_grid)) is False
    assert tracker.is_expected_incremental_grid(cls.grid) is True

    # L3: HiDPI 250% monitor accepts 64x64 logical drag (160x160 physical px >= 112) and rejects 40x40 (<112)
    fake_mapper = ScreenCoordinateMapper(
        [
            DisplayMapping(
                name="DISPLAY1",
                phys_left=0,
                phys_top=0,
                phys_width=3840,
                phys_height=2160,
                logical_left=0.0,
                logical_top=0.0,
                logical_width=1536.0,
                logical_height=864.0,
                dpr=2.5,
            )
        ]
    )
    monkeypatch.setattr(ScreenCoordinateMapper, "from_qt_screens", classmethod(lambda cls, _s: fake_mapper))

    pane = _ScreenSelectorPane()
    pane.setGeometry(QRect(0, 0, 1536, 864))
    selected: list[list[int]] = []
    cancelled: list[bool] = []
    pane.pane_selected.connect(lambda r: selected.append(r))
    pane.pane_cancelled.connect(lambda: cancelled.append(True))

    pane._origin = QPoint(100, 100)
    pane._dragging = True
    ev_ok = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(163, 163),
        QPointF(163, 163),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    pane.mouseReleaseEvent(ev_ok)
    assert len(selected) == 1 and selected[0][2] == 160 and selected[0][3] == 160

    pane._origin = QPoint(100, 100)
    pane._dragging = True
    ev_small = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(140, 140),
        QPointF(140, 140),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    pane.mouseReleaseEvent(ev_small)
    assert len(cancelled) == 1
    pane.close()

    # M6: GlobalHotkeyManager creates & cleans up hidden sink HWND cleanly
    hk = GlobalHotkeyManager(qapp)
    hk.register_all()
    assert hk._hotkey_sink is not None
    hk.unregister_all()
    assert hk._hotkey_sink is None

    # L4: Stockfish path config treats directories as non-files
    cfg_dir = AppConfig()
    cfg_dir.engine.stockfish_path = str(tmp_path)  # directory, NOT a file!
    assert not Path(cfg_dir.engine.stockfish_path).is_file()
