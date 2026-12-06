// 확인용 캡처와 MP4용 프레임 추출 (Playwright). 사용법:
//   node snap.cjs snap 0 0.8 1.8 3.3 5   -> snaps/t_*.png
//   node snap.cjs export 60              -> frames/0000.png ... (초당 60장)
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
const GSAP = process.env.GSAP_LOCAL;               // CDN이 막힌 환경에서만 로컬 gsap로 대체
const [mode, ...rest] = process.argv.slice(2);
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
if (GSAP) await p.route('**/gsap.min.js', r => r.fulfill({ path: GSAP, contentType: 'text/javascript' }));
await p.goto('file://' + path.resolve('index.html') + '?clean=1' + (process.env.BG ? '&bg=' + process.env.BG : '')); await p.waitForFunction(() => window.__seek);
await p.evaluate(() => document.fonts.ready); await p.waitForTimeout(500);
const shoot = async (t, fn) => { await p.evaluate(t => window.__seek(t), t); await p.screenshot({ path: fn }); };
if (mode === 'snap') { fs.mkdirSync('snaps', { recursive: true }); for (const t of rest) await shoot(+t, `snaps/t_${(+t).toFixed(2)}.png`); }
else { const fps = +(rest[0] || 60); fs.mkdirSync('frames', { recursive: true });
  for (let i = 0; i < 5 * fps; i++) { await shoot(i / fps, `frames/${String(i).padStart(4, '0')}.png`); if (i % fps === 0) console.log('frame', i); } }
await b.close();
})();
