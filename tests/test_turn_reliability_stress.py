"""Regression tests for high-reliability turn tracking under HiDPI shift, 3-arrow glow +
solid threat arrow overlays, settle-window races, and confirmed turn desync self-healing.
"""

from __future__ import annotations

import time
from pathlib import Path

import chess
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import AnalysisResult, EngineLine, RecognizedState
from chess_overlay.pipeline.controller import (
    PipelineController,
    _estimate_overlay_shift,
    _shift_overlay_layer,
)
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker
from tests.conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from tests.test_audit2_regressions import _DwmCompositingCapturer
from tests.test_state_tracker import _board_to_classification
from tests.test_zero_flicker_overlay import _FullOverlayBridge, _wire_bridge

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not STOCKFISH_PATH.exists(),
    reason="Bundled model or Stockfish missing",
)

LIGHT_RGB = (240, 217, 181)
DARK_RGB = (181, 136, 99)


class _ShiftedDwmCapturer(_DwmCompositingCapturer):
    """DWM compositing capturer simulating Windows HiDPI sub-board integer pixel shift."""

    def __init__(self, initial_frame: np.ndarray, shift_xy: tuple[int, int] = (2, 2)) -> None:
        super().__init__(initial_frame)
        self._shift_xy = shift_xy

    def sync_overlay(self, overlay: OverlayWindow) -> None:
        super().sync_overlay(overlay)
        sx, sy = self._shift_xy
        if sx != 0 or sy != 0:
            with self._ov_lock:
                if self._ov_rgba is not None:
                    ox, oy = self._ov_origin
                    self._ov_origin = (ox + sx, oy + sy)


def _user_high_load_config() -> AppConfig:
    cfg = AppConfig()
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.num_arrows = 3
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.overlay.show_move_pill = False
    cfg.overlay.show_corner_brackets = True
    cfg.overlay.show_coordinates = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.depth = 14
    cfg.engine.movetime_ms = 160
    cfg.engine.use_movetime = True
    cfg.engine.multipv = 3
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 64
    cfg.vision.scan_interval_ms = 16
    cfg.vision.stability_frames = 1
    return cfg


def _move_hl(mv_uci: str | None, white_at_bottom: bool) -> list[tuple[int, int]]:
    if not mv_uci:
        return []
    mv = chess.Move.from_uci(mv_uci)
    if white_at_bottom:
        return [
            (7 - chess.square_rank(mv.from_square), chess.square_file(mv.from_square)),
            (7 - chess.square_rank(mv.to_square), chess.square_file(mv.to_square)),
        ]
    return [
        (chess.square_rank(mv.from_square), 7 - chess.square_file(mv.from_square)),
        (chess.square_rank(mv.to_square), 7 - chess.square_file(mv.to_square)),
    ]


def _render_desktop(
    board: chess.Board,
    white_at_bottom: bool,
    last_move_uci: str | None = None,
    premove_squares: list[tuple[int, int]] = (),
) -> np.ndarray:
    bgr = render_board_bgr(
        board.fen(),
        512,
        light_rgb=LIGHT_RGB,
        dark_rgb=DARK_RGB,
        white_at_bottom=white_at_bottom,
        highlights=_move_hl(last_move_uci, white_at_bottom),
    )
    if premove_squares:
        sq = 512 // 8
        red_bgr = np.array([75, 70, 235], dtype=np.float32)
        for r, c in premove_squares:
            y0, y1 = r * sq, (r + 1) * sq
            x0, x1 = c * sq, (c + 1) * sq
            patch = bgr[y0:y1, x0:x1].astype(np.float32)
            bgr[y0:y1, x0:x1] = np.clip(np.round(patch * 0.45 + red_bgr * 0.55), 0, 255).astype(np.uint8)
    return embed_board_in_desktop(bgr, 1280, 800, 260, 120)


def test_estimate_overlay_shift_recovers_hidpi_offset_static_and_moved(qapp) -> None:
    """`_estimate_overlay_shift` must recover exact integer offsets in [-3..+3] on both
    static boards and boards where a piece moved under one of 3 glow arrows + solid threat arrow.
    """
    cfg = _user_high_load_config()
    ov = OverlayWindow(cfg.overlay)
    try:
        fen = "r1bq1rk1/bpp2pp1/p1np1n1p/4p3/4P3/1BPP1N1P/PP1N1PP1/R1BQ1RK1 w - - 0 10"
        b0 = render_board_bgr(fen, 512, light_rgb=LIGHT_RGB, dark_rgb=DARK_RGB, white_at_bottom=False)
        b_moved_obj = chess.Board(fen)
        b_moved_obj.push_uci("f1e1")
        b_moved = render_board_bgr(
            b_moved_obj.fen(),
            512,
            light_rgb=LIGHT_RGB,
            dark_rgb=DARK_RGB,
            white_at_bottom=False,
            highlights=_move_hl("f1e1", False),
        )

        from chess_overlay.models import BoardDetection, BoardRect

        ov.set_board_detection(
            BoardDetection(
                rect=BoardRect(260, 120, 512, 512),
                confidence=0.99,
                light_rgb=LIGHT_RGB,
                dark_rgb=DARK_RGB,
            )
        )
        analysis = AnalysisResult(
            fen=fen,
            turn="w",
            white_at_bottom=False,
            depth=14,
            lines=(
                EngineLine(rank=1, uci_moves=("f1e1", "g8h8"), san_moves=("Re1", "Kh8"), score_cp=35, mate_in=None, depth=14),
                EngineLine(rank=2, uci_moves=("d2c4",), san_moves=("Nc4",), score_cp=28, mate_in=None, depth=14),
                EngineLine(rank=3, uci_moves=("b3c2",), san_moves=("Bc2",), score_cp=20, mate_in=None, depth=14),
            ),
        )
        ov.set_analysis(analysis)
        snap = ov.render_board_interior_overlay(size=512)
        assert snap is not None
        alpha_u8, ov_bgr_u8, _mask = snap

        for true_dx, true_dy in ((0, 0), (2, 2), (-2, 1), (1, 0), (3, -2)):
            a_s = _shift_overlay_layer(alpha_u8, true_dx, true_dy).astype(np.float32)[:, :, None] / 255.0
            ov_s = _shift_overlay_layer(ov_bgr_u8, true_dx, true_dy).astype(np.float32)

            comp_static = np.clip(np.round(ov_s * a_s + b0.astype(np.float32) * (1.0 - a_s)), 0, 255).astype(
                np.uint8
            )
            dx, dy, err = _estimate_overlay_shift(comp_static, b0, alpha_u8, ov_bgr_u8, max_r=3)
            assert (dx, dy) == (true_dx, true_dy), f"static shift mismatch: got {(dx, dy)}, err={err:.2f}"
            assert err < 2.5

            comp_moved = np.clip(np.round(ov_s * a_s + b_moved.astype(np.float32) * (1.0 - a_s)), 0, 255).astype(
                np.uint8
            )
            dx_m, dy_m, err_m = _estimate_overlay_shift(comp_moved, b0, alpha_u8, ov_bgr_u8, max_r=3)
            assert (dx_m, dy_m) == (true_dx, true_dy), f"moved shift mismatch: got {(dx_m, dy_m)}, err={err_m:.2f}"
            assert err_m < 6.0
    finally:
        ov.close()


def test_settle_mode_never_commits_out_of_order_2ply_or_livelocks_on_spanning_move(qapp) -> None:
    """Reproduces both Root Cause #1 (out-of-order 2-ply turn inversion during settle_mode)
    and Root Cause #2 (spanning move touching settle_mask livelocking during settle_mode)
    under the user's exact 3-arrow glow + solid threat arrow + +2px HiDPI shift setup.
    """
    cfg = _user_high_load_config()
    b_base = chess.Board("r1bq1rk1/bpp2pp1/p1np1n1p/4p3/4P3/1BPP1N1P/PP1N1PP1/R1BQ1RK1 w - - 0 10")
    b_19 = b_base.copy()
    b_19.push_uci("f1e1")
    b_20 = b_19.copy()
    b_20.push_uci("g8h8")

    f_base = _render_desktop(b_base, False, "h7h6")
    f_19 = _render_desktop(b_19, False, "f1e1")
    f_20 = _render_desktop(b_20, False, "g8h8")

    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    det_obj = BoardDetector(160)
    eng = StockfishEngine(cfg.engine)
    try:
        # Part A: Force settle_mode (comp_ref=None) with f1e1 inside settle_mask and g8h8 on ~settle_mask,
        # then push BOTH f1e1 + g8h8 simultaneously -> MUST commit 2-ply with turn='w', NEVER invert to 'b'!
        cap_a = _ShiftedDwmCapturer(f_base, shift_xy=(2, 2))
        ov_a = OverlayWindow(cfg.overlay)
        ctrl_a = PipelineController(cfg, cap_a, det_obj, clf, eng)
        ctrl_a.enable_clear_ack(True)
        br_a = _FullOverlayBridge(ov_a, cap_a, ctrl_a)
        _wire_bridge(ctrl_a, br_a)
        ctrl_a.start()
        try:
            dl = time.perf_counter() + 4.0
            while time.perf_counter() < dl and not br_a.analyses:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            t_set = time.perf_counter() + 0.35
            while time.perf_counter() < t_set:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            # Force active settle_mode with f1 & e1 in settle_mask while g8 & h8 stay untouched
            with ctrl_a._lock:
                ctrl_a._composite_ref = None
                ctrl_a._comp_full_ref = None
                ctrl_a._overlay_painted_at = time.perf_counter()
                ctrl_a._composite_ready_at = time.perf_counter() + 0.30
                ctrl_a._overlay_paint_deadline = time.perf_counter() + 0.50
                ctrl_a._saw_overlay_pixels = False
                mask = ctrl_a._overlay_touch_mask.copy()
                mask[0, 2] = True  # f1 (wab=False)
                mask[0, 3] = True  # e1 (wab=False)
                mask[7, 1] = False  # g8 untouched
                mask[7, 0] = False  # h8 untouched
                ctrl_a._overlay_touch_mask = mask
                ctrl_a._prev_overlay_touch_mask = mask.copy()

            cap_a.set_frame(f_20)
            dl_a = time.perf_counter() + 2.5
            while time.perf_counter() < dl_a:
                QCoreApplication.processEvents()
                st = ctrl_a._tracker.current_state
                if st and st.fen.split()[:2] == b_20.fen().split()[:2]:
                    break
                time.sleep(0.015)

            # Hold 300ms to confirm turn does NOT subsequently invert
            t_hold = time.perf_counter() + 0.30
            while time.perf_counter() < t_hold:
                QCoreApplication.processEvents()
                time.sleep(0.015)

            st_a = ctrl_a._tracker.current_state
            assert st_a is not None
            assert st_a.fen.split()[:2] == b_20.fen().split()[:2], f"Out-of-order settle inversion: {st_a.fen} ({st_a.status_note})"
        finally:
            ctrl_a.enable_clear_ack(False)
            ctrl_a.stop()
            ov_a.close()

        # Part B: Spanning move g8h8 arriving right during settle_mode (g8 touched, h8 untouched) ->
        # MUST resolve to b_20 with turn='w' and NEVER livelock!
        cap_b = _ShiftedDwmCapturer(f_base, shift_xy=(2, 2))
        ov_b = OverlayWindow(cfg.overlay)
        ctrl_b = PipelineController(cfg, cap_b, det_obj, clf, eng)
        ctrl_b.enable_clear_ack(True)
        br_b = _FullOverlayBridge(ov_b, cap_b, ctrl_b)
        _wire_bridge(ctrl_b, br_b)
        ctrl_b.start()
        try:
            dl = time.perf_counter() + 4.0
            while time.perf_counter() < dl and not br_b.analyses:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            t_set = time.perf_counter() + 0.35
            while time.perf_counter() < t_set:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            cap_b.set_frame(f_19)
            dl_19 = time.perf_counter() + 2.0
            while time.perf_counter() < dl_19:
                QCoreApplication.processEvents()
                st = ctrl_b._tracker.current_state
                if st and st.fen.split()[:2] == b_19.fen().split()[:2]:
                    break
                time.sleep(0.01)

            # Wait until settle_mode starts for b_19's new overlay (or force spanning mask in settle_mode)
            t_wait = time.perf_counter() + 0.30
            while time.perf_counter() < t_wait and ctrl_b._composite_ref is not None:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            with ctrl_b._lock:
                ctrl_b._composite_ref = None
                ctrl_b._comp_full_ref = None
                ctrl_b._overlay_painted_at = time.perf_counter()
                ctrl_b._composite_ready_at = time.perf_counter() + 0.25
                ctrl_b._overlay_paint_deadline = time.perf_counter() + 0.45
                ctrl_b._overlay_touch_mask[7, 1] = True  # g8 touched
                ctrl_b._overlay_touch_mask[7, 0] = False  # h8 untouched
                ctrl_b._prev_overlay_touch_mask[7, 0] = False

            cap_b.set_frame(f_20)
            dl_20 = time.perf_counter() + 2.5
            while time.perf_counter() < dl_20:
                QCoreApplication.processEvents()
                st = ctrl_b._tracker.current_state
                if st and st.fen.split()[:2] == b_20.fen().split()[:2] and ctrl_b._composite_ref is not None:
                    break
                time.sleep(0.015)

            st_b = ctrl_b._tracker.current_state
            assert st_b is not None
            assert st_b.fen.split()[:2] == b_20.fen().split()[:2], f"Spanning move stalled: {st_b.fen}"
            assert ctrl_b._composite_ref is not None, "Controller livelocked with composite_ref=None"
        finally:
            ctrl_b.enable_clear_ack(False)
            ctrl_b.stop()
            ov_b.close()
    finally:
        eng.close()


def test_hidpi_shifted_3arrow_glow_static_board_has_zero_settle_premove_flickers(qapp) -> None:
    """Under a +2px Windows HiDPI shift with opacity=1.0, 3 glow arrows, square highlights,
    and solid threat arrow, a multi-move game (including castling & king moves) must track
    every ply with exact turn and ZERO false `settle_premove_fallback` overlay flickers.
    """
    cfg = _user_high_load_config()
    b = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    moves = ["e1g1", "e8g8", "c2c3", "d7d6", "d2d4", "c5b6"]
    wab = False

    cap = _ShiftedDwmCapturer(_render_desktop(b, wab, "f8c5"), shift_xy=(2, 2))
    ov = OverlayWindow(cfg.overlay)
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    det_obj = BoardDetector(160)
    eng = StockfishEngine(cfg.engine)
    ctrl = PipelineController(cfg, cap, det_obj, clf, eng)
    ctrl.enable_clear_ack(True)
    br = _FullOverlayBridge(ov, cap, ctrl)

    clear_reasons: list[str] = []
    orig_begin = ctrl._begin_clean_scan

    def _track_begin(*args, **kwargs):
        clear_reasons.append(str(kwargs.get("reason", "")))
        return orig_begin(*args, **kwargs)

    ctrl._begin_clean_scan = _track_begin  # type: ignore[method-assign]
    _wire_bridge(ctrl, br)
    ctrl.start()
    try:
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not br.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        t_set = time.perf_counter() + 0.45
        while time.perf_counter() < t_set:
            QCoreApplication.processEvents()
            time.sleep(0.01)

        assert ctrl._overlay_shift_xy == (2, 2), f"Expected cached HiDPI shift (2,2), got {ctrl._overlay_shift_xy}"
        clear_reasons.clear()

        for uci in moves:
            b.push_uci(uci)
            cap.set_frame(_render_desktop(b, wab, uci))
            exp_pos, exp_turn = b.fen().split()[:2]
            dl_m = time.perf_counter() + 2.5
            while time.perf_counter() < dl_m:
                QCoreApplication.processEvents()
                st = ctrl._tracker.current_state
                if st and st.fen.split()[0] == exp_pos:
                    break
                time.sleep(0.015)
            # Let overlay paint and settle completely before next move
            t_hold = time.perf_counter() + 0.55
            while time.perf_counter() < t_hold:
                QCoreApplication.processEvents()
                time.sleep(0.015)
            st = ctrl._tracker.current_state
            assert st is not None
            assert st.fen.split()[:2] == [exp_pos, exp_turn], f"Move {uci}: got {st.fen}, expected {b.fen()}"

        premove_fallbacks = [r for r in clear_reasons if "settle_premove_fallback" in r]
        assert not premove_fallbacks, f"Unexpected static-board settle flickers under +2px shift: {clear_reasons}"
        assert len(clear_reasons) == 0, f"Expected zero-flicker tracking across all 6 plies, got clears={clear_reasons}"
    finally:
        ctrl.enable_clear_ack(False)
        ctrl.stop()
        ov.close()
        eng.close()


def test_ground_truth_sustained_highlight_heals_confirmed_desynced_turn_without_false_flips(qapp) -> None:
    """Tests both StateTracker turn-heal invariants AND live DWM Layer B 350ms static-board
    self-healing of a confirmed wrong turn with zero overlay blanking and zero false flips.
    """
    # Part A: Unit checks on StateTracker.is_expected_1ply_grid & heal_turn_from_highlight
    tracker = StateTracker(orientation_mode="white", turn_mode="auto", stability_frames=1)
    b0 = chess.Board()
    c0 = _board_to_classification(b0, white_at_bottom=True)
    tracker.update(c0)
    b1 = b0.copy()
    b1.push_uci("e2e4")
    c1 = _board_to_classification(b1, white_at_bottom=True)
    b2 = b1.copy()
    b2.push_uci("e7e5")
    c2 = _board_to_classification(b2, white_at_bottom=True)
    b_only_black = b0.copy()
    b_only_black.turn = chess.BLACK
    b_only_black.push_uci("e7e5")
    c_only_black = _board_to_classification(b_only_black, white_at_bottom=True)

    assert tracker.is_expected_1ply_grid(c1.grid) is True
    assert tracker.is_expected_1ply_grid(c_only_black.grid) is False
    assert tracker.is_expected_1ply_grid(c2.grid) is False

    # Never flip turn on starting position
    assert tracker.heal_turn_from_highlight(c0.grid, [(6, 4), (4, 4)], allow_override_confirmed=True) is None

    # Commit e2e4 (confirmed turn='b', castling='KQkq')
    st1 = tracker.update(c1, [(6, 4), (4, 4)])
    assert st1 is not None and st1.turn == "b" and tracker.is_turn_confirmed

    # Commit e7e5, then verify heal_turn_from_highlight rejects 3-square ambiguity & premove_squares
    st2 = tracker.update(c2, [(1, 4), (3, 4)])
    assert st2 is not None and st2.turn == "w"
    # Highlighting e2->e4 contradicts turn='w', but premove_squares or 3 squares MUST block override
    assert (
        tracker.heal_turn_from_highlight(
            st2.grid, [(6, 4), (4, 4)], premove_squares=[(7, 6), (5, 5)], allow_override_confirmed=True
        )
        is None
    )
    assert (
        tracker.heal_turn_from_highlight(
            st2.grid, [(6, 4), (4, 4), (0, 0)], allow_override_confirmed=True
        )
        is None
    )
    # Exact 2-square unambiguous highlight overrides confirmed turn and preserves castling rights + history
    healed_u = tracker.heal_turn_from_highlight(
        st2.grid, [(6, 4), (4, 4)], allow_override_confirmed=True
    )
    assert healed_u is not None
    assert healed_u.turn == "b"
    assert "KQkq" in healed_u.fen
    assert tracker._history[-1].turn == chess.BLACK

    # Part B: Live DWM test with +2px shift + 3-arrow glow + solid threat arrow
    cfg = _user_high_load_config()
    b_live = chess.Board("r1bq1r1k/bpp2pp1/p1np1n1p/4p3/4P3/1BPP1N1P/PP1N1PP1/R1BQR1K1 w - - 2 11")
    f_live = _render_desktop(b_live, False, "g8h8")

    cap = _ShiftedDwmCapturer(f_live, shift_xy=(2, 2))
    ov = OverlayWindow(cfg.overlay)
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    det_obj = BoardDetector(160)
    eng = StockfishEngine(cfg.engine)
    ctrl = PipelineController(cfg, cap, det_obj, clf, eng)
    ctrl.enable_clear_ack(True)
    br = _FullOverlayBridge(ov, cap, ctrl)

    clears: list[str] = []
    orig_begin = ctrl._begin_clean_scan
    ctrl._begin_clean_scan = lambda *a, **kw: (clears.append(str(kw.get("reason", ""))), orig_begin(*a, **kw))[1]  # type: ignore[method-assign]
    _wire_bridge(ctrl, br)
    ctrl.start()
    try:
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not br.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        t_set = time.perf_counter() + 0.45
        while time.perf_counter() < t_set:
            QCoreApplication.processEvents()
            time.sleep(0.01)

        # Force a CONFIRMED wrong turn ('b' instead of 'w') on the live board
        with ctrl._lock:
            assert ctrl._tracker._committed_board is not None
            assert ctrl._tracker._committed_state is not None
            wrong_b = ctrl._tracker._committed_board.copy(stack=False)
            wrong_b.turn = chess.BLACK
            wrong_b.ep_square = None
            st0 = ctrl._tracker._committed_state
            wrong_st = RecognizedState(
                fen=wrong_b.fen(),
                grid=st0.grid,
                confidences=st0.confidences,
                mean_confidence=st0.mean_confidence,
                min_confidence=st0.min_confidence,
                white_at_bottom=st0.white_at_bottom,
                turn="b",
                highlighted_squares=(),
                last_move_uci=st0.last_move_uci,
                in_check_square=None,
                is_valid=True,
                status_note="Injected confirmed wrong turn",
            )
            ctrl._tracker._committed_board = wrong_b
            ctrl._tracker._committed_state = wrong_st
            ctrl._tracker._turn_confirmed_by_move = True
            ctrl._state_committed_at = time.perf_counter()
            ctrl._turn_hl_checked_fen = None
        clears.clear()

        dl_h = time.perf_counter() + 1.8
        while time.perf_counter() < dl_h:
            QCoreApplication.processEvents()
            st = ctrl._tracker.current_state
            if st and st.turn == "w":
                break
            time.sleep(0.015)

        st_healed = ctrl._tracker.current_state
        assert st_healed is not None and st_healed.turn == "w", f"Failed to self-heal confirmed wrong turn: {st_healed}"
        assert len(clears) == 0, f"Self-heal should not blank overlay, got clears={clears}"

        # Part C: Hold static >0.6s after healing -> turn MUST stay 'w' (no false flip back to 'b'!)
        t_stable = time.perf_counter() + 0.65
        while time.perf_counter() < t_stable:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        st_after = ctrl._tracker.current_state
        assert st_after is not None and st_after.turn == "w"
        assert len(clears) == 0
    finally:
        ctrl.enable_clear_ack(False)
        ctrl.stop()
        ov.close()
        eng.close()
