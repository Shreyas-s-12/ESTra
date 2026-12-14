"""Compatibility facade delegating styling helpers to ui/theme/light_theme.py."""

from ui.theme.light_theme import apply_panel_shadow, build_light_stylesheet

apply_card_shadow = apply_panel_shadow
get_app_stylesheet = build_light_stylesheet
