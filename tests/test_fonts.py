"""Local Cairo faces are embedded in the stylesheet, not loaded from Google."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from src.fonts import CAIRO_FACES, FONT_DIR, cairo_font_face_css, cairo_font_stamp

ROOT = Path(__file__).resolve().parents[1]


def test_cairo_woff2_files_exist_and_stay_compact():
    assert FONT_DIR == ROOT / "assets" / "fonts"
    assert (FONT_DIR / "OFL.txt").is_file()
    total = 0
    for filename, weight, unicode_range in CAIRO_FACES:
        path = FONT_DIR / filename
        payload = path.read_bytes()
        assert payload.startswith(b"wOF2")
        assert path.suffix == ".woff2"
        assert len(payload) < 80_000
        total += len(payload)
        assert weight == "300 800"
        assert unicode_range.startswith("U+")
    # Arabic + Latin + Latin Extended, still far smaller than a TTF bundle.
    assert total < 120_000
    names = {name for name, _weight, _range in CAIRO_FACES}
    assert "Cairo-arabic.woff2" in names
    assert "Cairo-latin.woff2" in names


def test_font_css_inlines_local_faces():
    css = cairo_font_face_css()
    assert css.count("@font-face") == len(CAIRO_FACES)
    assert "font-family: 'Cairo'" in css
    assert "font-weight: 300 800" in css
    assert "font-display: block" in css
    assert "data:font/woff2;base64," in css
    assert "format('woff2')" in css
    assert "U+0600-06FF" in css
    assert "U+0000-00FF" in css
    assert "fonts.googleapis.com" not in css
    assert "fonts.gstatic.com" not in css
    assert "@import" not in css
    assert "http://" not in css
    assert "https://" not in css

    blobs = re.findall(r"base64,([A-Za-z0-9+/=]+)", css)
    assert len(blobs) == len(CAIRO_FACES)
    decoded = [base64.b64decode(blob) for blob in blobs]
    for payload in decoded:
        assert payload.startswith(b"wOF2")
    on_disk = [(FONT_DIR / name).read_bytes() for name, _w, _u in CAIRO_FACES]
    assert decoded == on_disk
    assert cairo_font_stamp()


def test_app_stylesheet_caches_local_font_not_google():
    main = (ROOT / "main.py").read_text(encoding="utf-8")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in main
    assert "fonts.gstatic.com" not in main
    assert "@import url" not in main
    assert "@st.cache_data" in main
    assert "def _app_stylesheet" in main
    assert "cairo_font_face_css()" in main
    assert "cairo_font_stamp()" in main
    # app.py executes main.py, so both entry points share the embedded face.
    assert "main.py" in app
