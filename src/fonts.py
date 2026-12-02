"""خط القاهرة محلياً: عربي ولاتيني، بلا طلب إلى Google Fonts."""

from __future__ import annotations

import base64
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"

# Variable faces (weight 300–800), the same subsets the UI used to request.
# Arabic + Latin are required; Latin Extended keeps names such as Erdős.
CAIRO_FACES: tuple[tuple[str, str, str], ...] = (
    (
        "Cairo-arabic.woff2",
        "300 800",
        "U+0600-06FF, U+0750-077F, U+0870-0891, U+0897-08E1, U+08E3-08FF, "
        "U+200C-200E, U+2010-2011, U+204F, U+2E41, U+FB50-FDFF, U+FE70-FE74, "
        "U+FE76-FEFC, U+102E0-102FB, U+10E60-10E7E, U+10EC2-10EC7, "
        "U+10EC9-10EEE, U+10EF0-10EFF, U+1EE00-1EE03, U+1EE05-1EE1F, "
        "U+1EE21-1EE22, U+1EE24, U+1EE27, U+1EE29-1EE32, U+1EE34-1EE37, "
        "U+1EE39, U+1EE3B, U+1EE42, U+1EE47, U+1EE49, U+1EE4B, U+1EE4D-1EE4F, "
        "U+1EE51-1EE52, U+1EE54, U+1EE57, U+1EE59, U+1EE5B, U+1EE5D, U+1EE5F, "
        "U+1EE61-1EE62, U+1EE64, U+1EE67-1EE6A, U+1EE6C-1EE72, U+1EE74-1EE77, "
        "U+1EE79-1EE7C, U+1EE7E, U+1EE80-1EE89, U+1EE8B-1EE9B, U+1EEA1-1EEA3, "
        "U+1EEA5-1EEA9, U+1EEAB-1EEBB, U+1EEF0-1EEF1",
    ),
    (
        "Cairo-latin-ext.woff2",
        "300 800",
        "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, "
        "U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, "
        "U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF",
    ),
    (
        "Cairo-latin.woff2",
        "300 800",
        "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, "
        "U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, "
        "U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD",
    ),
)


def cairo_font_stamp(font_dir: Path | None = None) -> str:
    """Stable cache key: file name, size, and mtime of each local face."""
    directory = font_dir or FONT_DIR
    parts: list[str] = []
    for filename, _weight, _unicode_range in CAIRO_FACES:
        path = directory / filename
        stat = path.stat()
        parts.append(f"{filename}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(parts)


def cairo_font_face_css(font_dir: Path | None = None) -> str:
    """@font-face rules whose sources are inlined woff2 data URIs."""
    directory = font_dir or FONT_DIR
    blocks: list[str] = []
    for filename, weight, unicode_range in CAIRO_FACES:
        payload = (directory / filename).read_bytes()
        if not payload.startswith(b"wOF2"):
            raise ValueError(f"{filename} is not a woff2 font")
        encoded = base64.b64encode(payload).decode("ascii")
        blocks.append(
            "@font-face {"
            " font-family: 'Cairo';"
            " font-style: normal;"
            f" font-weight: {weight};"
            " font-display: block;"
            f" src: url(data:font/woff2;base64,{encoded}) format('woff2');"
            f" unicode-range: {unicode_range};"
            " }"
        )
    return "\n".join(blocks)
