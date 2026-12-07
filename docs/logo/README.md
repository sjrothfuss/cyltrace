# Logo

A purple crayon labelled "Harold", after *Harold and the Purple Crayon*.

| File | What |
| --- | --- |
| `harold_logo.svg`, `harold_logo.png` | Wide logo (PNG 2000 × 660) |
| `harold_favicon.svg`, `harold_favicon.png` | Square icon: the crayon tip with an H (PNG 512 × 512) |
| `favicon.ico` | 16, 32 and 48 px |
| `apple-touch-icon.png` | 180 × 180 |

Lettering: Libre Baskerville Bold (SIL Open Font License), converted to
outlines, so the SVGs need no font installed.

## Regenerate

```bash
python -m pip install uharfbuzz fonttools brotli
python make_logo.py   # SVGs; downloads the font into fonts/ (git-ignored) once
node render.js        # PNGs and favicon.ico; needs Playwright (npm install playwright)
```

Shapes, colours and sizes are set in `make_logo.py`.
