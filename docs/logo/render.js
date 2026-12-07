// Render the logo SVGs (from make_logo.py) to PNGs and favicon.ico with
// Playwright's Chromium:  node render.js
//   harold_logo.png       2000 x 660 (2x)
//   harold_favicon.png    512 x 512
//   apple-touch-icon.png  180 x 180
//   favicon.ico           16, 32 and 48 px (PNG entries)
// Each size is rasterized from the SVG directly, not downscaled.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const here = __dirname;
const read = (f) => fs.readFileSync(path.join(here, f), 'utf8');

async function render(browser, svg, width, height, scale = 1) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  const sized = svg.replace(/width="\d+" height="\d+"/, `width="${width}" height="${height}"`);
  await page.setContent(`<body style="margin:0">${sized}</body>`);
  const png = await page.screenshot({ omitBackground: true, clip: { x: 0, y: 0, width, height } });
  await page.close();
  return png;
}

// An .ico holding PNG images (supported by all current browsers)
function ico(pngs) {
  const header = Buffer.alloc(6 + 16 * pngs.length);
  header.writeUInt16LE(1, 2); // type: icon
  header.writeUInt16LE(pngs.length, 4);
  let offset = header.length;
  pngs.forEach(([size, png], i) => {
    const e = 6 + 16 * i;
    header.writeUInt8(size % 256, e); // 0 means 256
    header.writeUInt8(size % 256, e + 1);
    header.writeUInt16LE(1, e + 4); // colour planes
    header.writeUInt16LE(32, e + 6); // bits per pixel
    header.writeUInt32LE(png.length, e + 8);
    header.writeUInt32LE(offset, e + 12);
    offset += png.length;
  });
  return Buffer.concat([header, ...pngs.map(([, png]) => png)]);
}

(async () => {
  const browser = await chromium.launch();
  const logo = read('harold_logo.svg');
  const favicon = read('harold_favicon.svg');
  const out = (f, data) => { fs.writeFileSync(path.join(here, f), data); console.log(f); };

  out('harold_logo.png', await render(browser, logo, 1000, 330, 2));
  out('harold_favicon.png', await render(browser, favicon, 512, 512));
  out('apple-touch-icon.png', await render(browser, favicon, 180, 180));
  const small = [];
  for (const n of [16, 32, 48]) small.push([n, await render(browser, favicon, n, n)]);
  out('favicon.ico', ico(small));
  await browser.close();
})();
