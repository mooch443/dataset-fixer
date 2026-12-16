import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { glob, readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dirname, '../../build/fixer.potoo.dev');
const mime = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.html': 'text/html', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.json': 'application/json' };

const server = createServer(async (req, res) => {
  const { pathname } = new URL(req.url, 'http://localhost');
  const file = resolve(root, '.' + pathname + (pathname.endsWith('/') ? 'index.html' : ''));
  try {
    assert(file.startsWith(root + sep));
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': mime[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${server.address().port}`;
const expected = {
  open: /detect[\s\S]*0: 'frog', 1: 'lizard', 2: 'bird'[\s\S]*'train'/,
  validate: /Validation passed\s+Skipped 0\s+Fixed 0/,
  split: /'bird-a' train 2 images[\s\S]*'lizard-b' val 2 images/,
  tile: /tile pending export\s+Tile size 256\s+Overlap 0.25/,
  dry_run: /Dry run complete/,
};

let browser;
try {
  browser = await chromium.launch({ channel: 'chrome', chromiumSandbox: true });
  const page = await browser.newPage();
  const errors = [];
  let downloads = 0;
  page.on('pageerror', e => errors.push(e.message));
  page.on('response', r => { if (!r.ok()) errors.push(`${r.status()} ${r.url()}`); });
  page.on('request', r => {
    if (!r.url().startsWith(url) && r.url().startsWith('http')) errors.push(`External request: ${r.url()}`);
    if (r.url().includes('/python/')) downloads++;
  });
  // Check every distinct live program in the built pages, including the homepage.
  const cases = new Map();
  for await (const file of glob('**/index.html', {cwd: root})) {
    const html = await readFile(resolve(root, file), 'utf8');
    for (const match of html.matchAll(/data-example="([^"]+)"[^>]*>\s*<div class="live"/g)) {
      if (!cases.has(match[1])) cases.set(match[1], file.slice(0, -'index.html'.length));
    }
  }
  assert.deepEqual(new Set(cases.keys()), new Set(Object.keys(expected).map(name => 'data/' + name)));
  for (const path of new Set(cases.values())) {
    const names = [...cases].filter(([, pagePath]) => pagePath === path).map(([key]) => key.slice(5));
    const before = downloads;
    await page.goto(`${url}/${path}`);
    await page.waitForSelector('.cm-content');
    assert.equal(downloads, before, 'Python was fetched before Run');
    for (const name of names) {
      const block = page.locator(`[data-example="data/${name}"]`);
      const output = block.locator('pre');
      const sample = await output.textContent();
      if (name === 'open') assert(sample, 'The opening example needs sample output');
      const run = block.locator('[data-run]');
      await run.click();
      await block.locator('pre:not([data-status=busy]):visible').waitFor({timeout:135000});
      const result = await output.innerText();
      assert.equal(await output.getAttribute('data-status'), 'done', result);
      assert.doesNotMatch(result, /TqdmMonitorWarning|Traceback/);
      if (sample) assert.equal(await output.textContent(), sample);
      assert.match(result, expected[name]);
      console.log(`Verified browser example ${name}`);
      if (name === 'split') {
        const editor = block.locator('.cm-content');
        await editor.fill("print('dataset' in globals())");
        await run.click();
        await block.getByText('False', {exact:true}).waitFor();
        await editor.fill('while True: pass');
        await run.click();
        await block.getByRole('button', {name:'Stop'}).click();
        await block.locator('[data-reset]').click();
        assert.match(await editor.innerText(), /dataset.split/);
        assert.equal(await output.isVisible(), false);
      }
    }
  }
  await page.goto(url + '/training/train/');
  await page.getByRole('tab', {name:'RF-DETR'}).first().click();
  assert.equal(await page.locator('[role=tab][aria-selected=true]').getByText('RF-DETR').count(), 2);
  await page.goto(url + '/training/configure/');
  assert.equal(await page.getByRole('tab', {name:'RF-DETR'}).getAttribute('aria-selected'), 'true');
  await page.goto(url + '/loading/formats/');
  await page.getByRole('tab', {name:'Semantic segmentation'}).click();
  await page.goto(url + '/plotting/datasets/');
  assert.equal(await page.getByRole('tab', {name:'Semantic segmentation'}).getAttribute('aria-selected'), 'true');
  for (const [width, height] of [[390,844],[1400,900]]) {
    await page.setViewportSize({width,height});
    for (const path of ['','training/train/', 'api/dataset/', 'plotting/predictions/']) {
      await page.goto(url + '/' + path);
      await page.evaluate(() => document.fonts.ready);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Overflow on ${path} at ${width}px`);
    }
  }
  const found = await page.evaluate(async () => {
    const pagefind = await import('/pagefind/pagefind.js');
    const { results } = await pagefind.search('negative_tiles');
    return Promise.all(results.slice(0, 8).map(async r => (await r.data()).url));
  });
  assert(found.some(path => path.includes('/api/dataset/')), 'Dataset missing in search results');
  assert.deepEqual(errors, []);
  console.log('Verified synchronized tabs, local search and mobile and desktop widths.');
} finally {
  await browser?.close();
  server.close();
}
