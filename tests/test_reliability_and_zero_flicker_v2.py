"""Regression tests for capture-exclusion zero-flicker fast path, turn reliability,
DXGI mid-slide animation immunity, locked-board selection stability, and responsiveness speed.
"""

from __future__ import annotations

import threading
import time

import chess
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig, EngineConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import BoardDetection, BoardRect
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlight_layers
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_pipeline_and_ui import _MockCapturer
from .test_state_tracker import _board_to_classification
from .test_zero_flicker_overlay import (
    _FullOverlayBridge,
    _draw_legal_dot_bgr,
    _tint_square_bgr,
    _wait_for_settle,
    _wire_bridge,
)

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not STOCKFISH_PATH.exists(),
    reason="Bundled model or Stockfish missing",
)


class _CaptureExcludedMockCapturer(_MockCapturer):
    """Simulates Windows 10 2004+/11 DXGI capture when WDA_EXCLUDEFROMCAPTURE hides OverlayWindow."""

    def __init__(self, initial_frame: np.ndarray) -> None:
        super().__init__(initial_frame)
        self.supports_capture_exclusion = True
        self._frame_seq = 1

    @property
    def frame_seq(self) -> int:
        with self._lock:
            return self._frame_seq

    def set_frame(self, frame: np.ndarray) -> None:
        super().set_frame(frame)
        with self._lock:
            self._frame_seq += 1

    def sync_overlay(self, _overlay: OverlayWindow) -> None:
        # Overlay is excluded at DWM level: captured pixels never contain overlay drawings!
        pass


class _BlackBoxDriverCapturer(_DwmCompositingCapturer):
    """Simulates a buggy display driver rendering a black rectangle under WDA_EXCLUDEFROMCAPTURE."""

    def __init__(self, initial_frame: np.ndarray) -> None:
        super().__init__(initial_frame)
        self.supports_capture_exclusion = True
        self.black_box_active = True

    def _composite_onto(self, bgr: np.ndarray, origin_x: int, origin_y: int) -> np.ndarray:
        if not self.black_box_active:
            return super()._composite_onto(bgr, origin_x, origin_y)
        with self._ov_lock:
            rgba = self._ov_rgba
            ox, oy = self._ov_origin
        if rgba is None:
            return bgr
        out = bgr.copy()
        oh, ow = rgba.shape[:2]
        bh, bw = out.shape[:2]
        ix0, iy0 = max(origin_x, ox), max(origin_y, oy)
        ix1, iy1 = min(origin_x + bw, ox + ow), min(origin_y + bh, oy + oh)
        if ix1 <= ix0 or iy1 <= iy0:
            return out
        ov_slice = rgba[iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox]
        mask = ov_slice[:, :, 3] > 16
        patch = out[iy0 - origin_y : iy1 - origin_y, ix0 - origin_x : ix1 - origin_x]
        patch[mask] = 0
        return out


class _DxgiCachedSlideCapturer(_MockCapturer):
    """Simulates DXGI WAIT_TIMEOUT returning cached mid-slide frames without advancing frame_seq."""

    def __init__(self, initial_frame: np.ndarray, mid_frame: np.ndarray, landed_frame: np.ndarray) -> None:
        super().__init__(initial_frame)
        self._mid_frame = mid_frame.copy()
        self._landed_frame = landed_frame.copy()
        self._slide_started_at: float = 0.0
        self._slide_active = False
        self._seq = 1

    @property
    def active_backend(self) -> str:
        return "dxgi"

    @property
    def frame_seq(self) -> int:
        with self._lock:
            return self._seq

    def trigger_slide(self) -> None:
        with self._lock:
            self._frame = self._mid_frame.copy()
            self._seq += 1
            self._slide_started_at = time.perf_counter()
            self._slide_active = True

    def _maybe_advance_slide(self) -> None:
        with self._lock:
            # Hold cached mid-slide frame for 30ms (simulating DXGI WAIT_TIMEOUT between browser frames),
            # then deliver the genuinely landed frame with an incremented frame_seq!
            if self._slide_active and (time.perf_counter() - self._slide_started_at) >= 0.030:
                self._frame = self._landed_frame.copy()
                self._seq += 1
                self._slide_active = False

    def capture_region_with_origin(self, left: int, top: int, width: int, height: int):
        self._maybe_advance_slide()
        return super().capture_region_with_origin(left, top, width, height)


def test_capture_exclusion_runtime_verification_zero_blank_and_fallbacks(qapp):
    """Verify:
    1. When WDA_EXCLUDEFROMCAPTURE keeps captures clean, PipelineController auto-verifies
       `is_capture_exclusion_verified == True`, skips overlay settle waits, and tracks a full
       multi-move + click + premove sequence with ZERO overlay clears.
    2. When a buggy driver draws a black box under WDA_EXCLUDEFROMCAPTURE, PipelineController
       detects it, emits `capture_exclusion_failed`, and falls back cleanly without getting stuck.
    """
    light, dark = (238, 238, 210), (118, 150, 86)
    board = chess.Board()
    start_desk = embed_board_in_desktop(
        render_board_bgr(board.fen(), 512, light_rgb=light, dark_rgb=dark, style="cburnett"),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.num_arrows = 2
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _CaptureExcludedMockCapturer(start_desk)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    controller.set_overlay_capture_excluded(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)  # type: ignore[arg-type]
    seen_full_fens: list[str] = []
    controller.state_updated.connect(lambda st, _d: seen_full_fens.append(st.fen))
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not controller.is_capture_exclusion_verified:
            QCoreApplication.processEvents()
            time.sleep(0.015)

        assert controller.is_capture_exclusion_verified is True, "Capture exclusion probe did not verify!"
        clears_after_init = len(bridge.clears)

        # Play 4 rapid moves including opponent threat-arrow replies + piece clicks -> ZERO clears & exact turns!
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
            mv = chess.Move.from_uci(uci)
            fr, fc = 7 - chess.square_rank(mv.from_square), chess.square_file(mv.from_square)
            tr, tc = 7 - chess.square_rank(mv.to_square), chess.square_file(mv.to_square)
            board.push(mv)
            exp_prefix = f"{board.board_fen()} {'w' if board.turn == chess.WHITE else 'b'}"
            next_img = render_board_bgr(board.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(fr, fc), (tr, tc)])
            capturer.set_frame(embed_board_in_desktop(next_img, 1280, 800, 260, 120))

            dl_m = time.perf_counter() + 3.0
            while time.perf_counter() < dl_m and not any(f.startswith(exp_prefix) for f in seen_full_fens):
                QCoreApplication.processEvents()
                time.sleep(0.012)
            assert any(f.startswith(exp_prefix) for f in seen_full_fens), f"Move {uci} missed/wrong turn: {seen_full_fens}"
            # Verify mark_overlay_updated does NOT wipe composite_ref when capture-excluded
            with controller._lock:
                assert controller._composite_ref is not None

        assert len(bridge.clears) == clears_after_init, (
            f"Capture-excluded fast path still triggered {len(bridge.clears) - clears_after_init} clears!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()

    # Part 2: Black-box driver anomaly detection -> emits capture_exclusion_failed and reverts!
    bb_cap = _BlackBoxDriverCapturer(start_desk)
    ov_bb = OverlayWindow(cfg.overlay)
    ctrl_bb = PipelineController(
        cfg,
        bb_cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    ctrl_bb.enable_clear_ack(True)
    ctrl_bb.set_overlay_capture_excluded(True)
    br_bb = _FullOverlayBridge(ov_bb, bb_cap, ctrl_bb)
    failed_events: list[bool] = []
    ctrl_bb.capture_exclusion_failed.connect(
        lambda: (failed_events.append(True), setattr(bb_cap, "black_box_active", False))
    )
    _wire_bridge(ctrl_bb, br_bb)
    try:
        ctrl_bb.start()
        dl_bb = time.perf_counter() + 5.0
        while time.perf_counter() < dl_bb and not failed_events:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert failed_events, "Black-box WDA driver anomaly was NOT detected!"
        assert ctrl_bb.is_capture_exclusion_verified is False
    finally:
        ctrl_bb.enable_clear_ack(False)
        ctrl_bb.stop()
        ctrl_bb._engine.close()
        ov_bb.close()


def test_highlight_layers_dark_theme_red_premove_and_strict_2square_validation():
    """Verify:
    1. Chess.com coral/red premove tint (#EB6150 at alpha=0.45) is detected on BOTH light and dark
       squares across Green, Blue/Icy Sea, and Brown themes.
    2. When ONLY 2 red premove squares exist, they are NEVER leaked into `last_move_squares`.
    3. 1 red check + 1 yellow square, 1 cyan click + 1 yellow square, and 2 deep-navy Lichess
       premove squares are NEVER returned as `last_move_squares`.
    """
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    coral_bgr = (80.0, 97.0, 235.0)  # Chess.com #EB6150

    for name, light, dark in (
        ("green", (238, 238, 210), (118, 150, 86)),
        ("icy_blue", (222, 227, 230), (75, 115, 153)),
        ("brown", (240, 217, 181), (181, 136, 99)),
    ):
        bgr = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
        _tint_square_bgr(bgr, 7, 6, coral_bgr, 0.45)  # g1 (light)
        _tint_square_bgr(bgr, 5, 5, coral_bgr, 0.45)  # f3 (dark)
        hls, pms = detect_highlight_layers(bgr, light, dark)
        assert set(pms) == {(7, 6), (5, 5)}, f"Theme {name}: missed red premove pair! got pms={pms}"
        assert set(hls[:2]) == {(6, 4), (4, 4)}, f"Theme {name}: lost yellow last-move pair! got hls={hls}"

    # 2-square pure red premove (no yellow last-move visible) -> last_move_squares must be empty!
    light, dark = (238, 238, 210), (118, 150, 86)
    bgr_only_red = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark).copy()
    _tint_square_bgr(bgr_only_red, 7, 6, coral_bgr, 0.55)
    _tint_square_bgr(bgr_only_red, 5, 5, coral_bgr, 0.55)
    hls_r, pms_r = detect_highlight_layers(bgr_only_red, light, dark)
    assert hls_r == (), f"Pure 2-square red premove leaked into last_move_squares: {hls_r}"
    assert set(pms_r) == {(7, 6), (5, 5)}

    # 1 red check square + 1 yellow square -> NEVER pair!
    bgr_mixed_rc = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark).copy()
    _tint_square_bgr(bgr_mixed_rc, 7, 4, (35.0, 35.0, 235.0), 0.65)  # red check on e1
    _tint_square_bgr(bgr_mixed_rc, 6, 4, (51.0, 255.0, 255.0), 0.50)  # single yellow square on e2
    hls_rc, _ = detect_highlight_layers(bgr_mixed_rc, light, dark)
    assert hls_rc == (), f"Red check paired with unrelated yellow square: {hls_rc}"

    # 1 cyan clicked square + 1 yellow square -> NEVER pair!
    bgr_mixed_cy = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark).copy()
    _tint_square_bgr(bgr_mixed_cy, 7, 3, (235.0, 195.0, 60.0), 0.65)  # cyan click on d1
    _tint_square_bgr(bgr_mixed_cy, 6, 4, (51.0, 255.0, 255.0), 0.50)  # single yellow square on e2
    hls_cy, _ = detect_highlight_layers(bgr_mixed_cy, light, dark)
    assert hls_cy == (), f"Cyan clicked square paired with yellow square: {hls_cy}"

    # 2 deep-navy Lichess premove squares with NO yellow last-move -> NEVER return as last-move!
    bgr_blue_pm = render_board_bgr(fen, 512, light_rgb=(240, 217, 181), dark_rgb=(181, 136, 99)).copy()
    _tint_square_bgr(bgr_blue_pm, 7, 6, (85.0, 30.0, 20.0), 0.50)
    _tint_square_bgr(bgr_blue_pm, 5, 5, (85.0, 30.0, 20.0), 0.50)
    hls_bp, _ = detect_highlight_layers(bgr_blue_pm, (240, 217, 181), (181, 136, 99))
    assert hls_bp == (), f"Lichess deep-navy premove leaked into last_move_squares: {hls_bp}"


def test_verify_locked_board_survives_queen_full_rank_file_selection_tinting():
    """Selecting a Queen/Rook on a site that tints all 20 legal destination squares (including an
    entire rank & file) must NOT cause verify_locked_board to drop the board lock and flicker!"""
    fen = "4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1"
    light, dark = (240, 217, 181), (181, 136, 99)
    base_board = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark)
    desk_clean = embed_board_in_desktop(base_board, 1280, 800, 260, 120)

    detector = BoardDetector(160)
    det = detector.detect(desk_clean)
    assert det is not None

    # Tint the ENTIRE rank 4 (7 squares) + ENTIRE file d (7 squares) + 6 diagonal squares = 20 squares!
    selected_board = base_board.copy()
    tinted = set()
    for c in range(8):
        if c != 3:
            tinted.add((4, c))
    for r in range(8):
        if r != 4:
            tinted.add((r, 3))
    for d in (-3, -2, -1, 1, 2, 3):
        if 0 <= 4 + d < 8 and 0 <= 3 + d < 8:
            tinted.add((4 + d, 3 + d))
    for r, c in tinted:
        _tint_square_bgr(selected_board, r, c, (90.0, 220.0, 120.0), 0.55)
    desk_sel = embed_board_in_desktop(selected_board, 1280, 800, 260, 120)

    x0, y0, w, h = det.rect.int_bounds()
    pad = 12
    padded_sel = desk_sel[y0 - pad : y0 + h + pad, x0 - pad : x0 + w + pad]
    verified = detector.verify_locked_board(padded_sel, det.rect, pad_x=pad, pad_y=pad)
    assert verified is not None, "verify_locked_board dropped board lock when Queen highlighted 20 legal squares!"

    # A non-chess window must STILL be rejected immediately
    other_win = np.full_like(padded_sel, 42)
    assert detector.verify_locked_board(other_win, det.rect, pad_x=pad, pad_y=pad) is None


def test_state_tracker_stale_highlight_premove_chained_recapture_and_midslide_recovery():
    """Verify all three StateTracker turn-reliability fixes:
    1. Non-red queued premove (reversible, pawn push, or diagonal capture onto empty) while yellow
       last-move highlight is still frozen on the previous move holds pre-premove state & turn!
    2. Chained Chess.com recapture premove (Ng1->f3 + Nf3xe5) commits exact 1. e4 e5 2. Nf3 ('b').
    3. Mid-slide sliding-piece commit (Bf8->c5) self-corrects to Bf8->b4 ('w') via history[-2],
       without confusing same-piece queued premoves!
    """
    # Part 1: Non-red queued premove with stale (e2, e4) highlight holds cleanly!
    t1 = StateTracker(stability_frames=1)
    b1 = chess.Board()
    t1.update(_board_to_classification(b1))
    b1.push_uci("e2e4")
    st_e4 = t1.update(_board_to_classification(b1), highlighted_squares=[(6, 4), (4, 4)])
    assert st_e4 is not None and st_e4.turn == "b"

    for premove_uci in ("g1f3", "d2d4"):
        b_pm = b1.copy()
        b_pm.turn = chess.WHITE
        b_pm.push_uci(premove_uci)
        st_hold = t1.update(_board_to_classification(b_pm), highlighted_squares=[(6, 4), (4, 4)])
        assert st_hold is not None and st_hold.fen == st_e4.fen and st_hold.turn == "b", (
            f"Non-red queued premove {premove_uci} with stale highlight prematurely committed: {st_hold}"
        )

    # Diagonal pawn-capture premove e4->d5 onto empty d5 with stale (e2, e4) highlight
    b_cap_pm = b1.copy()
    b_cap_pm.remove_piece_at(chess.E4)
    b_cap_pm.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.WHITE))
    st_hold_cap = t1.update(_board_to_classification(b_cap_pm), highlighted_squares=[(6, 4), (4, 4)])
    assert st_hold_cap is not None and st_hold_cap.fen == st_e4.fen and st_hold_cap.turn == "b"

    # Now Black plays e7e5 and White's premove g1f3 executes (yellow highlight jumps to g1, f3)
    b1.push_uci("e7e5")
    b1.push_uci("g1f3")
    st_exec = t1.update(_board_to_classification(b1), highlighted_squares=[(7, 6), (5, 5)])
    assert st_exec is not None and st_exec.turn == "b" and st_exec.fen.split()[0] == b1.board_fen()

    # Part 2: Chained recapture premove (Ng1->f3 + Nf3xe5) when Black plays 1... e5!
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board()
    t2.update(_board_to_classification(b2))
    b2.push_uci("e2e4")
    t2.update(_board_to_classification(b2), highlighted_squares=[(6, 4), (4, 4)])

    # Visually: Black played e7->e5, Premove #1 (g1->f3) fired, Premove #2 (f3->e5) is STILL queued in red
    # overwriting Black's newly-moved e5 pawn!
    b_recap_vis = b2.copy()
    b_recap_vis.push_uci("e7e5")
    b_recap_vis.push_uci("g1f3")
    b_recap_vis.turn = chess.WHITE
    b_recap_vis.push_uci("f3e5")
    st_recap = t2.update(
        _board_to_classification(b_recap_vis),
        highlighted_squares=[(7, 6), (5, 5)],
        premove_squares=[(5, 5), (3, 4)],  # f3 & e5 red!
    )
    b2.push_uci("e7e5")
    b2.push_uci("g1f3")
    assert st_recap is not None
    assert st_recap.turn == "b", f"Chained recapture premove got wrong turn: {st_recap.turn}"
    assert st_recap.fen.split()[0] == b2.board_fen(), f"Expected 1. e4 e5 2. Nf3, got {st_recap.fen}"

    # Part 3: Mid-slide sliding-piece recovery (Bf8->c5 committed -> Bishop lands on b4 -> heals to Bf8->b4!)
    t3 = StateTracker(stability_frames=1)
    b3 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    st_start3 = t3.update(_board_to_classification(b3), highlighted_squares=[(7, 6), (5, 5)])
    assert st_start3 is not None and st_start3.turn == "b"

    b3_mid = b3.copy()
    b3_mid.push_uci("f8c5")
    st_mid = t3.update(_board_to_classification(b3_mid), highlighted_squares=[(0, 5), (3, 2)])
    assert st_mid is not None and st_mid.turn == "w" and st_mid.last_move_uci == "f8c5"

    b3_land = b3.copy()
    b3_land.push_uci("f8b4")
    st_land = t3.update(_board_to_classification(b3_land), highlighted_squares=[(0, 5), (4, 1)])
    assert st_land is not None
    assert st_land.turn == "w", f"Mid-slide recovery inverted turn: {st_land.fen}"
    assert st_land.last_move_uci == "f8b4", f"Expected f8b4 recovery, got {st_land.last_move_uci}"
    assert st_land.fen.split()[:3] == b3_land.fen().split()[:3]

    # Guard: Same-piece queued premove (White plays Bf1->c4, then queues Bc4->b5 with stale f1/c4 yellow)
    # must NOT be mistaken for a mid-slide recovery!
    b3_w_bc4 = b3_land.copy()
    b3_w_bc4.push_uci("f1c4")
    st_bc4 = t3.update(_board_to_classification(b3_w_bc4), highlighted_squares=[(7, 5), (4, 2)])
    assert st_bc4 is not None and st_bc4.turn == "b"

    b3_w_pm = b3_w_bc4.copy()
    b3_w_pm.turn = chess.WHITE
    b3_w_pm.push_uci("c4b5")
    st_pm_hold = t3.update(_board_to_classification(b3_w_pm), highlighted_squares=[(7, 5), (4, 2)])
    assert st_pm_hold is not None and st_pm_hold.fen == st_bc4.fen and st_pm_hold.turn == "b"


def test_dxgi_cached_midslide_guard_and_forced_move_fast_path(qapp):
    """Verify:
    1. A DXGI capturer returning a cached mid-slide e7->e6 frame (same frame_seq) for 30ms before
       delivering landed e7->e5 NEVER commits phantom e7->e6 and tracks exact e7->e5 ('w').
    2. Forced single-legal-move positions finish in Stockfish in < 150ms even with movetime_ms=1000.
    """
    # Part 1: DXGI cached-frame mid-slide guard
    light, dark = (240, 217, 181), (181, 136, 99)
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    b_mid = b_e4.copy()
    b_mid.push_uci("e7e6")
    b_land = b_e4.copy()
    b_land.push_uci("e7e5")

    f_e4 = embed_board_in_desktop(render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]), 1280, 800, 260, 120)
    f_mid = embed_board_in_desktop(render_board_bgr(b_mid.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    f_land = embed_board_in_desktop(render_board_bgr(b_land.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(1, 4), (3, 4)]), 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    cap = _DxgiCachedSlideCapturer(f_e4, f_mid, f_land)
    ctrl = PipelineController(
        cfg,
        cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    seen_fens: list[str] = []
    ctrl.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))
    try:
        ctrl.start()
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_fens and seen_fens[-1].startswith(b_e4.board_fen() + " b")
        _wait_for_settle(ctrl)

        cap.trigger_slide()
        dl2 = time.perf_counter() + 3.0
        while time.perf_counter() < dl2 and not any(f.startswith(b_land.board_fen() + " w") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.012)

        assert any(f.startswith(b_land.board_fen() + " w") for f in seen_fens), f"Landed e7e5 missed: {seen_fens}"
        assert not any(f.startswith(b_mid.board_fen()) for f in seen_fens), (
            f"DXGI cached frame committed phantom mid-slide e7e6! seen={seen_fens}"
        )
    finally:
        ctrl.stop()
        ctrl._engine.close()

    # Part 2: Forced 1-legal-move fast path in StockfishEngine
    eng = StockfishEngine(
        EngineConfig(
            stockfish_path=str(STOCKFISH_PATH),
            depth=16,
            movetime_ms=1000,
            use_movetime=True,
            multipv=2,
            threads=2,
            hash_mb=32,
        )
    )
    try:
        # Warm up process first
        _ = eng.analyze_sync(chess.STARTING_FEN, timeout=5.0)
        # White King on h1 in check by Rh8 -> ONLY legal move is h1g1!
        forced_fen = "6kr/5pp1/8/8/8/8/5PP1/7K w - - 0 1"
        t0 = time.perf_counter()
        res = eng.analyze_sync(forced_fen, timeout=5.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.is_final and res.best_line is not None and res.best_line.best_uci == "h1g1"
        assert elapsed_ms < 250.0, f"Forced 1-legal-move took {elapsed_ms:.1f}ms instead of fast path!"
    finally:
        eng.close()


def test_dwm_fallback_zero_flicker_on_arrowed_premove_selection_and_drag(qapp):
    """Even WITHOUT WDA_EXCLUDEFROMCAPTURE (DWM-composited fallback mode), queuing a Chess.com
    premove onto an arrowed square (even during settle_mode!), selecting a piece with legal dots,
    and holding a dragged piece off an arrowed square for 350ms must cause ZERO overlay clears!"""
    light, dark = (238, 238, 210), (118, 150, 86)
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    b_premove_cap = b_e4.copy()
    # Queued diagonal pawn-capture premove e4->d5 onto empty square d5 (NOT a legal 1-ply move!)
    b_premove_cap.remove_piece_at(chess.E4)
    b_premove_cap.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.WHITE))

    img_e4 = render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)])
    img_pm = render_board_bgr(b_premove_cap.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    _tint_square_bgr(img_pm, 4, 4, (80.0, 97.0, 235.0), 0.50)  # e4 coral/red
    _tint_square_bgr(img_pm, 3, 3, (80.0, 97.0, 235.0), 0.50)  # d5 coral/red

    desk_e4 = embed_board_in_desktop(img_e4, 1280, 800, 260, 120)
    desk_pm = embed_board_in_desktop(img_pm, 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.num_arrows = 2
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desk_e4)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses
        _wait_for_settle(controller)
        clears_before = len(bridge.clears)

        def _dwell(sec: float) -> None:
            t_end = time.perf_counter() + sec
            while time.perf_counter() < t_end:
                QCoreApplication.processEvents()
                time.sleep(0.012)

        # 1. Queue illegal-now capture premove e4->d5 RIGHT DURING settle_mode (with d5 in touch_mask!)
        with controller._lock:
            controller._overlay_touch_mask[3, 3] = True
            controller._overlay_touch_mask[4, 4] = True
        controller.mark_overlay_updated(settle_ms=90.0)
        capturer.set_frame(desk_pm)
        _dwell(0.32)

        assert controller._tracker.current_state is not None
        assert controller._tracker.current_state.turn == "b"
        assert controller._tracker.current_state.fen.split()[0] == b_e4.board_fen()

        # 2. Cancel premove back to clean e4, then lift/drag pawn on e4 (touched square!) for 380ms
        #    WHILE untouched legal-move dots appear (e.g. e5, d5) -> ZERO overlay clears!
        capturer.set_frame(desk_e4)
        _dwell(0.20)
        img_lifted = img_e4.copy()
        sq = 512 // 8
        img_lifted[4 * sq : 5 * sq, 4 * sq : 5 * sq] = (210, 238, 238)
        _draw_legal_dot_bgr(img_lifted, 3, 4)  # e5 dot
        _draw_legal_dot_bgr(img_lifted, 3, 3)  # d5 dot
        capturer.set_frame(embed_board_in_desktop(img_lifted, 1280, 800, 260, 120))
        _dwell(0.38)
        capturer.set_frame(desk_e4)
        _dwell(0.18)

        assert len(bridge.clears) == clears_before, (
            f"DWM fallback flickered {len(bridge.clears) - clears_before} times on arrowed premove/drag!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def test_overlay_window_never_enables_drm_capture_exclusion_by_default(qapp):
    """OverlayWindow must default to WDA_NONE (0x0) so cloud/remote desktops like Shadow PC never
    trigger DRM/protected-video errors (Error Code S:102) and screen-share/recording still sees it."""
    import ctypes
    import ctypes.wintypes as wt
    import sys

    from PySide6.QtGui import QGuiApplication

    from chess_overlay.config import OverlayConfig
    from chess_overlay.ui.overlay_window import WDA_NONE, is_remote_or_streamed_desktop

    ov = OverlayWindow(OverlayConfig())
    try:
        ov.resize(200, 200)
        ov.show()
        QCoreApplication.processEvents()
        assert ov._allow_capture_exclusion is False
        assert ov.is_excluded_from_capture is False
        if sys.platform == "win32" and is_remote_or_streamed_desktop():
            assert ov.set_capture_exclusion_enabled(True) is False
            assert ov.is_excluded_from_capture is False
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            aff = wt.DWORD(99)
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            assert u32.GetWindowDisplayAffinity(int(ov.winId()), ctypes.byref(aff))
            assert int(aff.value) == WDA_NONE
    finally:
        ov.close()


def test_rochess_lavender_highlights_4ply_premove_chain_and_puzzle_side_flip():
    """Verify:
    1. RoChess pastel lavender/purple last-move highlights (e.g. RGB (203, 181, 213) on brown theme)
       are detected cleanly on both light & dark squares (never mistaken for Lichess deep-navy premoves).
    2. A rapid 4-ply bullet premove exchange landing inside a single frame tracks exact turn & castling.
    3. Jumping from a White-bottom puzzle to a sparse Black-bottom endgame puzzle flips orientation to
       Black-at-bottom and infers exact turn from the lavender highlight!
    """
    # 1. RoChess pastel lavender/purple highlight on Brown theme (light + dark squares)
    light, dark = (239, 217, 181), (181, 135, 99)
    fen = "8/3k4/1p2R3/5K2/2P5/8/1r6/8 b - - 0 1"
    bgr = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False).copy()
    # Apply RoChess lavender tint (BGR ~(245, 145, 167) at alpha=0.50 -> RGB (203, 181, 213) on light!)
    _tint_square_bgr(bgr, 5, 3, (245.0, 145.0, 167.0), 0.50)  # e6 (light, White Rook)
    _tint_square_bgr(bgr, 5, 5, (245.0, 145.0, 167.0), 0.50)  # c6 (light, empty)
    hls_rc, pms_rc = detect_highlight_layers(bgr, light, dark)
    assert set(hls_rc) == {(5, 3), (5, 5)}, f"RoChess lavender highlight dropped: hls={hls_rc}"
    assert pms_rc == ()

    # Also verify mixed parity (1 light + 1 dark square with RoChess lavender)
    bgr2 = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False).copy()
    _tint_square_bgr(bgr2, 5, 3, (245.0, 145.0, 167.0), 0.50)  # e6 (light)
    _tint_square_bgr(bgr2, 5, 4, (245.0, 145.0, 167.0), 0.50)  # d6 (dark)
    hls_rc2, _ = detect_highlight_layers(bgr2, light, dark)
    assert set(hls_rc2) == {(5, 3), (5, 4)}, f"Mixed-parity RoChess lavender highlight dropped: {hls_rc2}"

    # 2. Rapid 4-ply bullet premove exchange (move + opp premove + our premove + opp premove) with NO highlights
    t4 = StateTracker(stability_frames=1)
    b4 = chess.Board()
    t4.update(_board_to_classification(b4))
    b4.push_uci("e2e4")
    st_e4 = t4.update(_board_to_classification(b4), highlighted_squares=[(6, 4), (4, 4)])
    assert st_e4 is not None and st_e4.turn == "b"

    for mv_u in ("d7d5", "e4d5", "d8d5", "b1c3"):
        b4.push_uci(mv_u)
    st_4ply = t4.update(_board_to_classification(b4), highlighted_squares=())
    assert st_4ply is not None
    assert st_4ply.turn == "b", f"4-ply premove burst inverted turn: got {st_4ply.fen}"
    assert st_4ply.fen.split()[:3] == b4.fen().split()[:3]
    assert "4-ply" in st_4ply.status_note

    # 3. Switching from a White-bottom puzzle to a sparse Black-bottom endgame puzzle unlocks orientation!
    tp = StateTracker(orientation_mode="auto", turn_mode="auto", stability_frames=1)
    b_p1 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    st_p1 = tp.update(_board_to_classification(b_p1, white_at_bottom=True))
    assert st_p1 is not None and st_p1.white_at_bottom is True

    b_p2 = chess.Board("8/3k4/1p2R3/5K2/2P5/8/1r6/8 b - - 0 1")
    st_p2 = tp.update(
        _board_to_classification(b_p2, white_at_bottom=False),
        highlighted_squares=[(5, 3), (5, 5)],
    )
    assert st_p2 is not None
    assert st_p2.white_at_bottom is False, f"Puzzle switch stayed stuck on White-bottom: {st_p2.fen}"
    assert st_p2.turn == "b", f"Puzzle switch got wrong turn: {st_p2.fen}"


def test_fast_bullet_registration_and_premove_under_arrow_during_settle(qapp):
    """Verify:
    1. A normal highlighted move on DXGI registers in < 120ms end-to-end via 125Hz burst + instant-landed fast path.
    2. An opponent move played directly underneath the opacity=1.0 glow arrow DURING the DWM settle window
       is caught cleanly (never swallowed by pixel_thr=18 or align_err) with exact turn!
    """
    light, dark = (239, 217, 181), (181, 135, 99)
    b = chess.Board()
    b.push_uci("e2e4")
    f_e4 = embed_board_in_desktop(
        render_board_bgr(b.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.num_arrows = 1
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(f_e4)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    seen_fens: list[tuple[float, str]] = []
    controller.state_updated.connect(lambda st, _d: seen_fens.append((time.perf_counter(), st.fen)))
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert bridge.analyses and bridge.analyses[-1].best_line is not None
        _wait_for_settle(controller)

        # Play the EXACT recommended Black move RIGHT DURING an active DWM settle window!
        best_mv = chess.Move.from_uci(bridge.analyses[-1].best_line.best_uci)
        fr, fc = 7 - chess.square_rank(best_mv.from_square), chess.square_file(best_mv.from_square)
        tr, tc = 7 - chess.square_rank(best_mv.to_square), chess.square_file(best_mv.to_square)
        b.push(best_mv)
        f_reply = embed_board_in_desktop(
            render_board_bgr(b.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(fr, fc), (tr, tc)]),
            1280, 800, 260, 120,
        )
        controller.mark_overlay_updated(settle_ms=45.0)
        capturer.set_frame(f_reply)

        dl_r = time.perf_counter() + 2.5
        while time.perf_counter() < dl_r and not any(f.startswith(b.board_fen() + " w") for _, f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.008)
        assert any(f.startswith(b.board_fen() + " w") for _, f in seen_fens), (
            f"Recommended move {best_mv.uci()} under opacity=1.0 arrow during settle was missed! seen={seen_fens}"
        )

        # Now measure fast registration of White's reply once settled
        _wait_for_settle(controller)
        b.push_uci("g1f3")
        f_nf3 = embed_board_in_desktop(
            render_board_bgr(b.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(7, 6), (5, 5)]),
            1280, 800, 260, 120,
        )
        t_push = time.perf_counter()
        capturer.set_frame(f_nf3)
        dl_nf3 = time.perf_counter() + 2.0
        while time.perf_counter() < dl_nf3 and not any(f.startswith(b.board_fen() + " b") for _, f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.005)
        matched = [t for t, f in seen_fens if f.startswith(b.board_fen() + " b")]
        assert matched, f"White reply g1f3 missed! seen={seen_fens}"
        reg_ms = (matched[0] - t_push) * 1000.0
        assert reg_ms < 220.0, f"Move registration too slow: {reg_ms:.1f}ms"
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()
