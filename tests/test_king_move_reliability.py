"""Regression tests ensuring top-left White King moves are never missed or swallowed."""

from __future__ import annotations

import time

import chess
import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.pipeline.controller import PipelineController, _expand_king_dirty_indices
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_state_tracker import _board_to_classification, _board_to_prob_classification
from .test_zero_flicker_overlay import _FullOverlayBridge, _wait_for_settle, _wire_bridge


def test_stage2b_duplicate_king_never_erases_moved_top_left_white_king():
    """When White King moves from top-left (0,0) -> (0,1) and old square (0,0) retains a ghost 'K',
    Stage 2b MUST demote the old square (0,0) to '.' (or refuse to erase (0,1)) rather than
    silently erasing the moved King back to the pre-move grid!"""
    # Black-bottom perspective: White King at h1 = (0, 0) in check by Rh8, moves to g1 = (0, 1)
    b0 = chess.Board("6kr/5pp1/8/8/8/8/5PP1/7K w - - 0 1")
    b1 = b0.copy()
    b1.push_uci("h1g1")

    t = StateTracker(orientation_mode="black", stability_frames=1)
    st0 = t.update(_board_to_prob_classification(b0, white_at_bottom=False))
    assert st0 is not None and st0.turn == "w" and st0.grid[0][0] == "K"

    # Case A: Residual ghost 'K' on vacated (0,0) (P(K)=0.55, P('.')=0.38) + moved 'K' on (0,1) (P(K)=0.88)
    cls_ghost = _board_to_prob_classification(
        b1,
        white_at_bottom=False,
        overrides={
            (0, 0): {"K": 0.55, ".": 0.38},
            (0, 1): {"K": 0.88, ".": 0.05},
        },
    )
    assert cls_ghost.grid[0][0] == "K" and cls_ghost.grid[0][1] == "K"
    st1 = t.update(cls_ghost)
    assert st1 is not None, "Moved top-left White King with residual ghost on old square was dropped!"
    assert st1.turn == "b", f"Overlay stayed on White's turn after Kh1->g1! got {st1.fen}"
    assert st1.last_move_uci == "h1g1"
    assert st1.grid[0][0] == "." and st1.grid[0][1] == "K"

    # Case B: Stale high-conf 'K' on old square (0,1) + moved 'K' on (0,2) with moderate P('.')=0.18:
    # repair_classification MUST NOT demote the new square (0,2) back to '.' (erasing the move!).
    b2 = b1.copy()
    b2.turn = chess.WHITE
    b2.push_uci("g1f1")
    cls_stale_dup = _board_to_prob_classification(
        b2,
        white_at_bottom=False,
        overrides={
            (0, 1): {"K": 0.98, ".": 0.005},
            (0, 2): {"K": 0.72, ".": 0.18},
        },
    )
    repaired = t.repair_classification(cls_stale_dup)
    assert repaired.grid != st1.grid, "Stage 2b erased the newly moved King back to the pre-move grid!"

    # Case C: Stationary duplicate (White Queen on d1 misread as 'K' while King stays on e1) STILL demotes d1 -> 'Q'
    t_stat = StateTracker(orientation_mode="white", stability_frames=1)
    bs = chess.Board()
    assert t_stat.update(_board_to_prob_classification(bs, white_at_bottom=True)) is not None
    cls_q_dup = _board_to_prob_classification(
        bs,
        white_at_bottom=True,
        overrides={(7, 3): {"K": 0.52, "Q": 0.42}},
    )
    rep_stat = t_stat.repair_classification(cls_q_dup)
    assert rep_stat.grid[7][3] == "Q" and rep_stat.grid[7][4] == "K"


def test_expand_king_dirty_indices_pairs_top_left_king_moves():
    """Touching either square of a top-left King move must auto-include its partner square in dirty_indices."""
    b0 = chess.Board("6k1/5ppp/8/8/8/8/5PPP/7K w - - 0 1")
    grid = _board_to_classification(b0, white_at_bottom=False).grid
    assert grid[0][0] == "K"

    # Only destination (0, 1) detected -> must pull in King source (0, 0)!
    exp1 = _expand_king_dirty_indices([1], grid)
    assert 0 in exp1 and 1 in exp1

    # Only King source (0, 0) detected -> must pull in neighbors (0,1), (1,0), (1,1)!
    exp2 = _expand_king_dirty_indices([0], grid)
    assert {0, 1, 8, 9}.issubset(set(exp2))


def test_end_to_end_dwm_top_left_white_king_moves_under_overlay_and_settle(qapp):
    """End-to-end PipelineController + DWM opacity=1.0 overlay + ONNX CNN + Stockfish:
    1. Black-bottom perspective with White King at top-left h1=(0,0) in check -> Kh1-g1 under
       overlay arrow with ZERO site highlights and rank coordinates -> commits 'b' to move!
    2. After Black replies, White King moves Kg1-h1 directly DURING an overlay settle window ->
       must NOT be swallowed by _lock_composite_ref_on_settle, flips turn to 'b'!
    3. White-bottom perspective with White King at top-left a8=(0,0) -> Ka8-b8 under opacity=1.0
       overlay and then Ka8-a7 while overlay is OFF during a settings settle window -> all tracked!
    """
    light, dark = (240, 217, 181), (181, 136, 99)

    def _add_coords(img: np.ndarray, wab: bool) -> np.ndarray:
        out = img.copy()
        sq = out.shape[0] // 8
        for r in range(8):
            lbl = str(8 - r) if wab else str(r + 1)
            col = (99, 136, 181) if (r % 2 == 0) else (181, 217, 240)
            cv2.putText(out, lbl, (3, r * sq + int(sq * 0.24)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
        return out

    # Part 1 & 2: Black at bottom -> White King is on top-left h1=(0,0) in check by Rh8 -> ONLY h1g1 is legal!
    b0 = chess.Board("6kr/5pp1/8/8/8/8/5PP1/7K w - - 0 1")
    assert [m.uci() for m in b0.legal_moves] == ["h1g1"]
    b1 = b0.copy()
    b1.push_uci("h1g1")
    b2 = b1.copy()
    b2.push_uci("g7g6")
    b3 = b2.copy()
    b3.push_uci("g1f1")

    f0 = embed_board_in_desktop(
        _add_coords(render_board_bgr(b0.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False), False),
        1280, 800, 260, 120,
    )
    f1 = embed_board_in_desktop(
        _add_coords(render_board_bgr(b1.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False), False),
        1280, 800, 260, 120,
    )
    f2 = embed_board_in_desktop(
        _add_coords(render_board_bgr(b2.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False), False),
        1280, 800, 260, 120,
    )
    f3 = embed_board_in_desktop(
        _add_coords(render_board_bgr(b3.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=False), False),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.vision.orientation_mode = "black"
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(f0)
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
    seen_full_fens: list[str] = []
    controller.state_updated.connect(lambda st, _d: seen_full_fens.append(st.fen))
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not (
            bridge.analyses and bridge.analyses[-1].best_line and bridge.analyses[-1].best_line.best_uci == "h1g1"
        ):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses and bridge.analyses[-1].best_line and bridge.analyses[-1].best_line.best_uci == "h1g1"
        _wait_for_settle(controller)

        # 1. Play Kh1->g1 directly under the opacity=1.0 emerald arrow + square highlights (NO site highlights!)
        capturer.set_frame(f1)
        dl1 = time.perf_counter() + 4.5
        while time.perf_counter() < dl1 and not any(f.startswith(b1.board_fen() + " b") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b1.board_fen() + " b") for f in seen_full_fens), (
            f"Top-left White King move Kh1->g1 missed! seen={seen_full_fens}"
        )
        _wait_for_settle(controller)

        # 2. Black plays Rh8->h6 -> White to move again; then play Kg1->h1 DURING an active settle window!
        capturer.set_frame(f2)
        dl2 = time.perf_counter() + 4.5
        while time.perf_counter() < dl2 and not any(f.startswith(b2.board_fen() + " w") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b2.board_fen() + " w") for f in seen_full_fens)
        # Immediately move White King Kg1->h1 right while overlay paint settle is active!
        capturer.set_frame(f3)
        dl3 = time.perf_counter() + 4.5
        while time.perf_counter() < dl3 and not any(f.startswith(b3.board_fen() + " b") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b3.board_fen() + " b") for f in seen_full_fens), (
            f"Top-left White King move Kg1->h1 during settle window was swallowed! seen={seen_full_fens}"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()

    # Part 3: White-bottom perspective -> White King on top-left a8=(0,0) moving during settings settle with overlay OFF!
    bw0 = chess.Board("K7/8/8/8/8/8/5ppp/6k1 w - - 0 1")
    bw1 = bw0.copy()
    bw1.push_uci("a8b8")
    bw2 = bw1.copy()
    bw2.push_uci("g1f1")
    bw3 = bw2.copy()
    bw3.push_uci("b8a7")

    fw0 = embed_board_in_desktop(
        _add_coords(render_board_bgr(bw0.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), True),
        1280, 800, 260, 120,
    )
    fw1 = embed_board_in_desktop(
        _add_coords(render_board_bgr(bw1.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), True),
        1280, 800, 260, 120,
    )
    fw2 = embed_board_in_desktop(
        _add_coords(render_board_bgr(bw2.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), True),
        1280, 800, 260, 120,
    )
    fw3 = embed_board_in_desktop(
        _add_coords(render_board_bgr(bw3.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), True),
        1280, 800, 260, 120,
    )

    cfg2 = AppConfig()
    cfg2.apply_speed_preset("bullet")
    cfg2.vision.orientation_mode = "white"
    cfg2.overlay.enabled = True
    cfg2.overlay.opacity = 1.0
    cfg2.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg2.engine.threads = 2
    cfg2.engine.hash_mb = 32

    cap2 = _DwmCompositingCapturer(fw0)
    ov2 = OverlayWindow(cfg2.overlay)
    ctrl2 = PipelineController(
        cfg2,
        cap2,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg2.engine),
    )
    ctrl2.enable_clear_ack(True)
    br2 = _FullOverlayBridge(ov2, cap2, ctrl2)
    seen2: list[str] = []
    ctrl2.state_updated.connect(lambda st, _d: seen2.append(st.fen))
    _wire_bridge(ctrl2, br2)

    try:
        ctrl2.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not br2.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert br2.analyses
        _wait_for_settle(ctrl2)

        # Ka8->b8 with ZERO highlights under opacity=1.0 overlay
        cap2.set_frame(fw1)
        dl1 = time.perf_counter() + 4.5
        while time.perf_counter() < dl1 and not any(f.startswith(bw1.board_fen() + " b") for f in seen2):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(bw1.board_fen() + " b") for f in seen2), f"Ka8->b8 missed! seen={seen2}"
        _wait_for_settle(ctrl2)

        # Black plays Kf1 -> White to move
        cap2.set_frame(fw2)
        dl2 = time.perf_counter() + 4.5
        while time.perf_counter() < dl2 and not any(f.startswith(bw2.board_fen() + " w") for f in seen2):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(bw2.board_fen() + " w") for f in seen2)
        _wait_for_settle(ctrl2)

        # Disable overlay (entering 220ms settings settle!) AND move White King Kb8->a7 during settle!
        cfg2.overlay.enabled = False
        ov2.update_config(cfg2.overlay)
        cap2.sync_overlay(ov2)
        ctrl2.notify_overlay_settings_changed(settle_ms=220.0)
        ctrl2.apply_config(cfg2, reanalyze=False)
        cap2.set_frame(fw3)

        dl3 = time.perf_counter() + 4.5
        while time.perf_counter() < dl3 and not any(f.startswith(bw3.board_fen() + " b") for f in seen2):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(bw3.board_fen() + " b") for f in seen2), (
            f"Kb8->a7 played during overlay-OFF settings settle was swallowed! seen={seen2}"
        )
    finally:
        ctrl2.enable_clear_ack(False)
        ctrl2.stop()
        ctrl2._engine.close()
        ov2.close()


def test_top_left_white_king_spanning_settle_mask_and_hidpi_shift_never_missed(qapp):
    """Verify two harsh real-world edge cases on a top-left White King:
    1. White King moves from an UNTOUCHED top-left square (0,0) into an overlay-TOUCHED square (0,1)
       directly while `comp_ref is None` (settle_mode active) -> MUST NOT park in _last_rejected_thumb
       or be swallowed by _lock_composite_ref_on_settle!
    2. Top-left White King moves under an opacity=1.0 overlay shifted by +2px (Windows 125%/150% DPI
       rounding) with ZERO site highlights -> MUST track cleanly and flip turn to 'b'!
    """
    light, dark = (240, 217, 181), (181, 136, 99)

    class _ShiftedDwmCapturer(_DwmCompositingCapturer):
        def __init__(self, initial_frame: np.ndarray, shift_px: int = 2) -> None:
            super().__init__(initial_frame)
            self._shift_px = shift_px

        def sync_overlay(self, overlay: OverlayWindow) -> None:
            super().sync_overlay(overlay)
            with self._ov_lock:
                if self._ov_rgba is not None:
                    ox, oy = self._ov_origin
                    self._ov_origin = (ox + self._shift_px, oy + self._shift_px)

    # White at bottom: White King at a8=(0,0) (untouched if Stockfish recommends another move)
    # Use a position where White has Ka8=(0,0) and Rd1->b8 or similar, then White plays Ka8->b8=(0,1)
    # while overlay has a +2px HiDPI shift AND ZERO site highlights!
    b0 = chess.Board("K7/8/8/8/8/3R4/5ppp/6k1 w - - 0 1")
    b1 = b0.copy()
    b1.push_uci("a8b8")
    b2 = b1.copy()
    b2.push_uci("g1f1")
    b3 = b2.copy()
    b3.push_uci("b8a8")

    f0 = embed_board_in_desktop(render_board_bgr(b0.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), 1280, 800, 260, 120)
    f1 = embed_board_in_desktop(render_board_bgr(b1.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), 1280, 800, 260, 120)
    f2 = embed_board_in_desktop(render_board_bgr(b2.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), 1280, 800, 260, 120)
    f3 = embed_board_in_desktop(render_board_bgr(b3.fen(), 512, light_rgb=light, dark_rgb=dark, white_at_bottom=True), 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.vision.orientation_mode = "white"
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.show_square_highlights = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _ShiftedDwmCapturer(f0, shift_px=2)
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
    seen: list[str] = []
    controller.state_updated.connect(lambda st, _d: seen.append(st.fen))
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses
        _wait_for_settle(controller)

        # Simulate settle_mode where ONLY destination (0,1) is in settle_mask while (0,0) is untouched!
        with controller._lock:
            mask = np.zeros((8, 8), dtype=bool)
            mask[0, 1] = True
            controller._overlay_touch_mask = mask
            controller._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)
            controller._composite_ref = None
            controller._comp_full_ref = None
            controller._overlay_painted_at = time.perf_counter()
            controller._composite_ready_at = time.perf_counter() + 0.12
            controller._overlay_paint_deadline = time.perf_counter() + 0.25
            controller._saw_overlay_pixels = False

        # Play Ka8->b8 spanning ~settle_mask (0,0) -> settle_mask (0,1) during active settle!
        capturer.set_frame(f1)
        dl1 = time.perf_counter() + 4.5
        while time.perf_counter() < dl1 and not any(f.startswith(b1.board_fen() + " b") for f in seen):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b1.board_fen() + " b") for f in seen), (
            f"Spanning-settle top-left King move Ka8->b8 was missed! seen={seen}"
        )
        _wait_for_settle(controller)

        # Black replies Kf1, then White plays Kb8->a8 under +2px HiDPI-shifted opacity=1.0 overlay!
        capturer.set_frame(f2)
        dl2 = time.perf_counter() + 4.5
        while time.perf_counter() < dl2 and not any(f.startswith(b2.board_fen() + " w") for f in seen):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b2.board_fen() + " w") for f in seen)
        _wait_for_settle(controller)

        capturer.set_frame(f3)
        dl3 = time.perf_counter() + 4.5
        while time.perf_counter() < dl3 and not any(f.startswith(b3.board_fen() + " b") for f in seen):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b3.board_fen() + " b") for f in seen), (
            f"+2px HiDPI-shifted top-left King move Kb8->a8 missed! seen={seen}"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()
