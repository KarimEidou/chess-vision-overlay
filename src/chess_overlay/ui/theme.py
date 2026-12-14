"""Warm parchment/cream light design system and Qt stylesheet for ChessVision Floating HUD."""

from __future__ import annotations

PALETTE = {
    "bg_shell": "#F1EDE7",
    "bg_card": "#FFFFFF",
    "bg_row_unselected": "#F6F3EE",
    "bg_pill": "#E3DDD5",
    "bg_pill_alt": "#DFD9D0",
    "bg_outline": "#EFEBE5",
    "bg_hover": "#EAE5DE",
    "border_shell": "#CFC8BF",
    "border_card": "#E2DDD5",
    "border_row": "#EAE5DD",
    "border_input": "#C4BDBA",
    "border_outline": "#C3BDB5",
    "border_outline_hover": "#A59E95",
    "border_active": "#1C1B17",
    "divider": "#D6D0C8",
    "coral": "#EE795C",
    "coral_hover": "#E56A4B",
    "slider_active": "#E88B72",
    "slider_groove": "#D2CCC4",
    "dark_btn": "#1C1B17",
    "dark_btn_hover": "#2E2C27",
    "text_primary": "#1C1B17",
    "text_top_moves": "#232030",
    "text_section": "#57524C",
    "text_secondary": "#7A746C",
    "text_hero_sub": "#847E76",
    "text_on_coral": "#FFF4EF",
    "text_on_dark": "#F4F1EC",
}

ARROW_RANK_COLORS: tuple[tuple[int, int, int], ...] = (
    (16, 185, 129),   # Rank 1: Vibrant Emerald
    (56, 189, 248),   # Rank 2: Sky Blue
    (167, 139, 250),  # Rank 3: Soft Violet
)
THREAT_ARROW_COLOR: tuple[int, int, int] = (244, 63, 94)  # Rose Red


LIGHT_STYLESHEET = """
QMainWindow {
    background: transparent;
}

QFrame#HudShell {
    background-color: #F1EDE7;
    border: 1px solid #CFC8BF;
    border-radius: 15px;
    color: #1C1B17;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 11px;
}

QFrame#HeaderBar {
    background: transparent;
    border: none;
    border-bottom: 1px solid #D6D0C8;
    border-top-left-radius: 14px;
    border-top-right-radius: 14px;
}

QFrame#HeaderBar[compact="true"] {
    border-bottom: none;
    border-radius: 14px;
}

QFrame#HeroCard {
    background-color: #FFFFFF;
    border: 1px solid #E2DDD5;
    border-radius: 11px;
}

QFrame#LineCard {
    background-color: #F6F3EE;
    border: 1px solid #EAE5DD;
    border-radius: 8px;
}

QFrame#LineCard[selected="true"] {
    background-color: #FFFFFF;
    border: 1px solid #E2DDD5;
}

QFrame#LineCard:hover {
    border-color: #CFC8BF;
}

QFrame#FenContainer {
    background-color: #FFFFFF;
    border: 1px solid #C4BDBA;
    border-radius: 7px;
}

QFrame#FenContainer:hover {
    border-color: #A59E95;
}

QLineEdit#FenInput {
    background: transparent;
    border: none;
    color: #1C1B17;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 11px;
    padding: 0px 2px 0px 6px;
    selection-background-color: #EE795C;
    selection-color: #FFF4EF;
}

QLabel {
    color: #1C1B17;
    background: transparent;
    font-family: "Segoe UI", system-ui, sans-serif;
}

QLabel#TopMovesHeader {
    color: #232030;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.7px;
}

QLabel#SectionTitle {
    color: #57524C;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
}

QLabel#FieldLabel {
    color: #3D3934;
    font-size: 11px;
    font-weight: 500;
}

QLabel#ValueLabel {
    color: #57524C;
    font-size: 11px;
    font-weight: 600;
}

QLabel#MutedLabel {
    color: #7A746C;
    font-size: 10px;
    font-weight: 500;
}

QLabel#HeroMove {
    color: #1C1B17;
    font-size: 13px;
    font-weight: 700;
}

QLabel#HeroMoveLive {
    color: #1C1B17;
    font-size: 22px;
    font-weight: 800;
}

QLabel#HeroSub {
    color: #847E76;
    font-size: 11px;
    font-weight: 500;
}

QLabel#ScoreBadge {
    background: transparent;
    color: #1C1B17;
    border: none;
    font-size: 17px;
    font-weight: 800;
    padding: 0px;
}

QLabel#ScoreBadgeNeg {
    background: transparent;
    color: #C94A2E;
    border: none;
    font-size: 17px;
    font-weight: 800;
    padding: 0px;
}

QLabel#HeroEvalCaption {
    color: #847E76;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.7px;
}

QFrame#FooterBar {
    background: transparent;
    border: none;
    border-top: 1px solid #D6D0C8;
    border-bottom-left-radius: 14px;
    border-bottom-right-radius: 14px;
}

QLabel#FooterStatus {
    color: #57524C;
    font-size: 11px;
    font-weight: 500;
}

QLabel#FooterBadge {
    background-color: #E3DDD5;
    color: #57524C;
    border: none;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 600;
}

QLabel#VersionBadge {
    max-height: 18px;
    background-color: #E3DDD5;
    color: #57524C;
    border: none;
    border-radius: 5px;
    padding: 1px 6px;
    font-size: 9.5px;
    font-weight: 700;
}

QToolTip {
    background-color: #1C1B17;
    color: #F4F1EC;
    border: 1px solid #3A3731;
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 11px;
}
"""

DARK_STYLESHEET = LIGHT_STYLESHEET
