"""Generate the Harold logo SVGs: harold_logo.svg (a purple crayon labelled
"Harold" drawing a line) and harold_favicon.svg (its tip, with an H).

The lettering is converted to outlines, so the SVGs need no font. The font,
Libre Baskerville Bold (SIL Open Font License), is downloaded from Google
Fonts into ./fonts/ on first run. Needs uharfbuzz, fonttools and brotli:

    python -m pip install uharfbuzz fonttools brotli
    python make_logo.py   # then: node render.js (PNGs and favicon.ico)
"""

import io
import math
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
FONT = HERE / "fonts" / "LibreBaskerville-Bold.ttf"
FONT_CSS = "https://fonts.googleapis.com/css2?family=Libre+Baskerville:wght@700"

PURPLE = "#6B3FA0"
PURPLE_DARK = "#4A2475"
PURPLE_DEEP = "#2E1250"
PURPLE_LIGHT = "#9B72CF"
CREAM = "#FFF6DC"

# Wax (dark) and paper wrapper (lighter), top to bottom across the crayon
GRADIENTS = f"""
    <linearGradient id="body" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{PURPLE_LIGHT}"/>
      <stop offset="0.28" stop-color="{PURPLE}"/>
      <stop offset="0.75" stop-color="{PURPLE_DARK}"/>
      <stop offset="1" stop-color="{PURPLE_DEEP}"/>
    </linearGradient>
    <linearGradient id="wrap" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#C3A6E8"/>
      <stop offset="0.3" stop-color="#9C78D0"/>
      <stop offset="0.8" stop-color="#7A54B0"/>
      <stop offset="1" stop-color="#5A3590"/>
    </linearGradient>"""


def fetch_font():
    """Download Libre Baskerville Bold (Latin) as TTF, if not present."""
    if FONT.exists():
        return
    from fontTools.ttLib import TTFont

    # a current-browser user agent, so Google Fonts serves woff2 subsets
    ua = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
    }
    get = lambda url: urllib.request.urlopen(  # noqa: E731
        urllib.request.Request(url, headers=ua)
    ).read()
    css = get(FONT_CSS).decode()
    latin = re.search(r"/\* latin \*/.*?url\((\S+?)\)", css, re.S)
    url = latin.group(1) if latin else re.search(r"url\((\S+?)\)", css).group(1)
    font = TTFont(io.BytesIO(get(url)))  # woff2
    font.flavor = None
    FONT.parent.mkdir(exist_ok=True)
    font.save(FONT)


def text_outline(text, cx, cy, max_w, max_h):
    """SVG path data of ``text`` shaped with HarfBuzz, scaled to fit a
    ``max_w`` x ``max_h`` box centred on (cx, cy)."""
    import uharfbuzz as hb
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont

    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(FONT))))
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {})
    tt = TTFont(FONT)
    glyphs, order = tt.getGlyphSet(), tt.getGlyphOrder()

    def draw(pen, scale, dx, dy):
        x = 0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            t = (scale, 0, 0, -scale, dx + (x + pos.x_offset) * scale,
                 dy - pos.y_offset * scale)
            glyphs[order[info.codepoint]].draw(TransformPen(pen, t))
            x += pos.x_advance

    bounds = BoundsPen(glyphs)
    draw(bounds, 1.0, 0, 0)
    x0, y0, x1, y1 = bounds.bounds
    scale = min(max_w / (x1 - x0), max_h / (y1 - y0))
    pen = SVGPathPen(glyphs)
    draw(pen, scale, cx - scale * (x0 + x1) / 2, cy - scale * (y0 + y1) / 2)
    return pen.getCommands()


def wavy_band(x, top, bottom, amp=7, waves=3.0, width=10):
    """Closed path of a vertical wavy wrapper stripe from y=top to y=bottom."""
    n = 40
    left, right = [], []
    for i in range(n + 1):
        y = top + (bottom - top) * i / n
        dx = amp * math.sin(2 * math.pi * waves * i / n)
        left.append((x + dx - width / 2, y))
        right.append((x + dx + width / 2, y))
    pts = left + right[::-1]
    return "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts) + " Z"


def trail():
    """Path of the line the crayon draws: out of the tip, around, and back
    beneath the crayon as a loose filament (never behind the body)."""
    p0, p1, p2, p3 = (934, 150), (988, 160), (990, 252), (920, 262)
    pts = []
    for i in range(41):  # cubic Bezier from the tip down past it
        t = i / 40
        w = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
        pts.append(tuple(sum(wi * p[k] for wi, p in zip(w, (p0, p1, p2, p3)))
                         for k in (0, 1)))
    for i in range(1, 121):  # wavy run back to the left
        t = i / 120
        pts.append((920 - 745 * t, 262 + 11 * math.sin(2 * math.pi * 1.6 * t)
                    + 3 * math.sin(17 * t)))
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def logo_svg():
    """The wide logo, 1000 x 330."""
    lettering = text_outline("Harold", 460, 150, 270, 50)
    top, bottom, cy = 92, 208, 150
    bands = "".join(
        f'<path d="{wavy_band(x, top, bottom)}" fill="{PURPLE_DEEP}" '
        'opacity="0.85"/>'
        for x in (205, 232, 688, 715)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 330" width="1000" height="330">
  <defs>{GRADIENTS}
    <filter id="wax" x="-5%" y="-20%" width="110%" height="140%">
      <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="3"/>
      <feDisplacementMap in="SourceGraphic" scale="5"/>
    </filter>
  </defs>

  <!-- the line Harold draws -->
  <path d="{trail()}" fill="none" stroke="{PURPLE}" stroke-width="19"
        stroke-linecap="round" stroke-linejoin="round" filter="url(#wax)"
        opacity="0.95"/>

  <!-- wax: back end, exposed body and cone tip -->
  <path d="M128,{top + 6} Q120,{top} 134,{top} L800,{top} L812,{top}
           L928,{cy - 9} Q942,{cy} 928,{cy + 9} L812,{bottom} L134,{bottom}
           Q120,{bottom} 128,{bottom - 6} Z" fill="url(#body)"/>
  <path d="M812,{top} L928,{cy - 9} L924,{cy - 2} L812,{top + 20} Z"
        fill="#FFFFFF" opacity="0.18"/>

  <!-- paper wrapper -->
  <rect x="170" y="{top - 3}" width="590" height="{bottom - top + 6}" rx="5"
        fill="url(#wrap)"/>
  <rect x="170" y="{top + 6}" width="590" height="9" fill="#FFFFFF" opacity="0.18"/>
  {bands}

  <!-- label -->
  <ellipse cx="460" cy="{cy}" rx="190" ry="46" fill="{PURPLE_DEEP}"/>
  <ellipse cx="460" cy="{cy}" rx="182" ry="39" fill="none" stroke="{CREAM}"
           stroke-width="2.5" opacity="0.85"/>
  <path d="{lettering}" fill="{CREAM}"/>
</svg>
"""


def favicon_svg():
    """The square favicon, 512 x 512: the crayon's front end pointing
    down-right, zoomed so the label circle nearly touches the top-left corner
    and the tip the bottom-right."""
    # Local coordinates: crayon along +x, origin at the canvas centre, then
    # rotated 45 degrees; the label circle and its H stay upright.
    w, cone0, tip, wrap_end = 150, 125, 300, 82  # half-width; x positions
    label_x, label_r = -50, 116
    margin_label, margin_tip = 16, 10  # canvas gaps at the two corners
    s = 2**-0.5
    lx = ly = 256 + label_x * s
    letter = text_outline("H", lx, ly, 156, 130)
    # zoom about the diagonal (the rounded tip ends at tip - 8)
    c0, t0 = lx - label_r, 256 + (tip - 8) * s
    k = (512 - margin_tip - margin_label) / (t0 - c0)
    a = margin_label - k * c0
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>{GRADIENTS}
  </defs>
  <g transform="translate({a:.2f} {a:.2f}) scale({k:.4f})">
  <g transform="translate(256 256) rotate(45)">
    <path d="M-900,{-w} L{cone0},{-w} L{tip - 16},-14 Q{tip},0 {tip - 16},14
             L{cone0},{w} L-900,{w} Z" fill="url(#body)"/>
    <path d="M{cone0},{-w} L{tip - 16},-14 L{tip - 23},-5 L{cone0},{-w + 40} Z"
          fill="#FFFFFF" opacity="0.18"/>
    <rect x="-900" y="{-w - 5}" width="{900 + wrap_end}" height="{2 * w + 10}"
          rx="7" fill="url(#wrap)"/>
    <rect x="-900" y="{-w + 12}" width="{900 + wrap_end}" height="17"
          fill="#FFFFFF" opacity="0.18"/>
  </g>
  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="{label_r}" fill="{PURPLE_DEEP}"/>
  <path d="{letter}" fill="{CREAM}"/>
  </g>
</svg>
"""


if __name__ == "__main__":
    fetch_font()
    for name, make in (("harold_logo", logo_svg), ("harold_favicon", favicon_svg)):
        (HERE / f"{name}.svg").write_text(make())
        print(HERE / f"{name}.svg")
