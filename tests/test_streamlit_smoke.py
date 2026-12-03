"""Smoke test headless untuk app.py menggunakan streamlit.testing.v1.AppTest (Pemilik: Daffa)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_all_pages_render_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Exception pada Dashboard: {at.exception}"

    # Uji perpindahan ke seluruh 7 halaman di sidebar
    sidebar_radio = at.sidebar.radio[0]
    for page_label in sidebar_radio.options:
        sidebar_radio.set_value(page_label).run()
        assert not at.exception, f"Exception pada halaman {page_label}: {at.exception}"
