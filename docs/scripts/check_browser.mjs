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
  open: /detect[\s\S]*0: 'frog',\s+1: 'lizard',\s+2: 'bird'[\s\S]*'train'/,
  visualize: /^Done$/,
  validate: /Required training split is missing or empty val\s+Checked splits \('train',\)/,
  api_repair: /Rejected IMG-Bird-10.txt Invalid or self-intersecting polygon\s+Fixed 1 Skipped 0/,
  split: /By photo → 6 folders[\s\S]*By folder → 0 folders[\s\S]*'bird-a' train 2 images/,
  tile: /tile pending export\s+Tile size 256\s+Overlap 0.25/,
  dry_run: /Dry run complete/,
  api_add: /images: 4 /,
  api_task: /Ready for box detection True/,
  api_rename: /0 frog → FROG.*2 bird → BIRD/s,
  api_move_class: /Before.*'train': 12.*After.*'test': 4/s,
  api_move_group: /Before.*'train': 12.*After.*'val': 2/s,
  balance: /images: 9 /,
};

let browser;
try {
  browser = await chromium.launch({ channel: 'chrome', chromiumSandbox: true });
  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  let downloads = 0;
  let chartRequests = 0;
  page.on('pageerror', e => errors.push(e.message));
  page.on('response', r => { if (!r.ok()) errors.push(`${r.status()} ${r.url()}`); });
  page.on('request', r => {
    if (!r.url().startsWith(url) && r.url().startsWith('http')) errors.push(`External request: ${r.url()}`);
    if (r.url().includes('/python/')) downloads++;
    if (r.url().includes('/render-chart.')) chartRequests++;
  });
  // A deep link must have the complete script even in a new browser session.
  await page.context().grantPermissions(['clipboard-write', 'clipboard-read'], {origin: url});
  const gitUrl = 'git+https://github.com/mooch443/dataset-fixer.git';
  for (const path of ['/', '/start/', '/training/train/']) {
    await page.goto(url + path);
    if (path === '/' || path === '/start/') {
      const index = page.locator('main a[href="/llms.txt"]').filter({hasText: 'llms.txt'});
      assert(await index.isVisible(), `Missing visible Markdown index on ${path}`);
    }
    const commands = await page.locator('main pre code').evaluateAll(nodes =>
      nodes.map(node => node.textContent).filter(text => text.startsWith('pip install ')));
    const expected = [`pip install ${gitUrl}`];
    if (path === '/training/train/') {
      expected.push(`pip install "dataset-fixer[rfdetr] @ ${gitUrl}"`, `pip install ${gitUrl}`,
                    `pip install "dataset-fixer[id] @ ${gitUrl}"`);
    }
    assert.deepEqual(commands.sort(), expected.sort(), `Install commands on ${path}`);
  }
  for (const [path, name, pattern] of [
    ['/training/train/', 'models/fine_tune_files', /result\.bundle\.path[\s\S]*base = df\.Model\("animals-model\.zip"\)[\s\S]*weights=base[\s\S]*adapted\.bundle\.path/],
    ['/training/train/', 'models/fine_tune', /result = session\.train\([\s\S]*base = result\.bundle\.path[\s\S]*weights=base/],
    ['/training/checkpoints/', 'models/resume_wandb', /TrainingSession\(resume=source\)[\s\S]*session\.train\([\s\S]*forge\.coreweave\.com\/wandb\/team\/project\/runs\/run123[\s\S]*start_training = False/],
    ['/inference/models/', 'models/local', /from dataset_fixer import Model\s+model = Model\("local.pt"\)/],
    ['/inference/models/', 'models/reopen', /Model\("animals-model.zip"\)/],
    ['/inference/predict/', 'models/reference', /task = "segment"[\s\S]*reference = dataset.export/],
    ['/api/model/', 'models/predict_files', /model = Model\("animals-model.zip"\)[\s\S]*dataset = Dataset.open\("dataset"\)[\s\S]*predictions = model.predict/],
    ['/plotting/reports/', 'data/report', /planned.export[\s\S]*original.compare/],
    ['/loading/validation/', 'data/duplicates', /copytree\("animals-split"[\s\S]*deep=True[\s\S]*duplicate_splits=/],
  ]) {
    await page.goto(url + path);
    if (path === '/inference/models/' || path === '/api/model/') {
      const content = await page.locator('main').innerText();
      for (const source of ['local.pt', 'animals-model.zip', 'wandb:team/project/run123',
                           'https://wandb.ai/team/project/runs/run123', 'https://forge.coreweave.com/wandb/team/project/runs/run123',
                           'gdrive:models/local.pt', '/content/drive/MyDrive/models/local.pt']) {
        assert(content.includes(`Model("${source}")`), `Missing ${source} on ${path}`);
      }
    }
    const card = page.locator(`[data-example="${name}"]`).first();
    const href = await card.locator('a[download][href^="/examples/"]').getAttribute('href');
    const script = await readFile(resolve(root, '.' + href), 'utf8');
    assert.match(script, pattern);
    if (name === 'data/duplicates') {
      assert.doesNotMatch(await card.locator('.operation').innerText(), /copytree|shutil/);
    }
    const direct = card.locator('[data-copy-code]');
    if (await direct.count()) {
      await direct.click();
      await direct.filter({hasText:'Copied ✓'}).waitFor();
      const code = await page.evaluate(() => navigator.clipboard.readText());
      if (name === 'models/fine_tune_files') {
        assert.match(code, /import dataset_fixer as df[\s\S]*df\.Dataset\.open\("dataset"\)[\s\S]*base = df\.Model\("animals-model\.zip"\)[\s\S]*with df\.TrainingSession\(\) as session:[\s\S]*session\.train\([\s\S]*weights=base/);
        assert.doesNotMatch(code, /synthetic\.generate/);
      } else {
        assert.match(code, /from dataset_fixer import .*Model/);
        assert.doesNotMatch(code, /TrainingSession/);
      }
    }
    await card.locator('[data-copy-script]').click();
    await card.locator('[data-copy-script]').filter({hasText:'Copied ✓'}).waitFor();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), script);
    await card.locator('summary').click();
    assert.equal(await card.locator('details pre code').textContent(), script);
  }
  console.log('Verified model source syntax and independent guide and API copies against downloads.');
  await page.goto(url + '/api/');
  const symbolLinks = scope => page.locator(scope).evaluateAll(links =>
    links.map(link => [link.textContent.trim(), link.dataset.apiKind]));
  const menu = await symbolLinks('.sidebar-content a[href^="/api/"]:not([href="/api/"])');
  assert.deepEqual(await symbolLinks('main tbody td:first-child a'), menu);
  assert.deepEqual([...new Set(menu.map(([, kind]) => kind))], ['Class', 'Function', 'Type alias']);
  for (const kind of ['Class', 'Function', 'Type alias']) {
    const names = menu.filter(([, type]) => type === kind).map(([name]) => name.toLowerCase());
    assert.deepEqual(names, [...names].sort());
    assert(!names.includes('__version__'));
  }
  const badge = locator => locator.evaluate(el => getComputedStyle(el, '::before').content);
  assert.match(await badge(page.locator('main a[href="/api/train/"]').first()), /ƒ/);
  await page.goto(url + '/loading/open/');
  assert.match(await badge(page.locator('main a[href="/api/dataset/"]').first()), /C/);
  assert.match(await badge(page.locator('main a[href="/api/dataset/#open"]').first()), /ƒ/);
  const location = page.locator('main a[href="/api/dataset/#open-location"]').first();
  assert.equal(await location.getAttribute('data-api-kind'), null);
  const tip = page.getByRole('tooltip');
  await location.hover();
  await tip.waitFor();
  assert.match(await tip.innerText(), /Dataset\.open[\s\S]*location: str \| Path[\s\S]*Dataset root, ZIP/);
  assert.equal(await location.getAttribute('aria-describedby'), 'api-preview');
  await tip.hover();
  await page.keyboard.press('Escape');
  await tip.waitFor({state:'hidden'});
  assert.equal(await location.getAttribute('aria-describedby'), null);
  await page.mouse.move(0, 0);
  await page.locator('main a[href="/api/dataset/#open"]').first().focus();
  await page.keyboard.press('Tab');
  await tip.waitFor();
  assert.match(await tip.innerText(), /location: str \| Path/);
  await page.keyboard.press('Enter');
  await page.waitForURL(url + '/api/dataset/#open-location');
  assert.match(await badge(page.locator('.sidebar-content a[href="/api/dataset/"] > span')), /C/);
  const parameters = page.locator('details').filter({ has: page.locator('#open-location') });
  await page.locator('#open-location').waitFor({ state: 'visible' });
  assert.equal(await parameters.locator('summary').innerText(), 'Parameters (15)');
  await parameters.locator('summary').click();
  assert.equal(await page.locator('#open-location').isVisible(), false);
  assert.equal(downloads, 0, 'Reading API previews should not load Python');
  console.log('Verified API previews on hover and keyboard focus, dismissal and deep linking.');
  const color = element => element.evaluate(el => getComputedStyle(el).color);
  await page.goto(url + '/api/dataset/#location');
  const field = page.locator('#location');
  await field.waitFor({state: 'visible'});
  const type = field.locator('..').locator('[data-syntax="Class"]').first();
  assert.equal(await type.textContent(), 'Path');
  assert.notEqual(await color(field.locator('code')), await color(type));
  const width = await field.evaluate(el => el.closest('td').clientWidth / el.closest('table').clientWidth);
  assert(width > .32 && width < .38, 'Expected a wider name column');

  async function checkTip(container, path, pattern) {
    const token = container.locator(`[data-syntax][data-api-path="${path}"]`).first();
    await token.hover();
    await tip.waitFor();
    assert.match(await tip.innerText(), pattern);
    await page.keyboard.press('Escape');
    await tip.waitFor({state:'hidden'});
  }

  await page.goto(url + '/integrations/wandb/');
  const offline = page.locator('[data-example="models/wandb_offline"]');
  await checkTip(offline.locator('.operation'), '/api/wandb/configure/', /wandb\.configure/);
  await offline.locator('summary').click();
  await checkTip(offline.locator('details'), '/api/trainingconfig/#epochs', /epochs: int/);
  await checkTip(offline.locator('details'), '/api/trainingsession/#train-config', /Parameter · TrainingSession\.train/);
  await page.goto(url + '/training/checkpoints/');
  const recovery = page.locator('[data-example="models/resume_wandb"] .operation');
  await checkTip(recovery, '/api/trainingsession/#init-resume', /Parameter · TrainingSession/);
  await checkTip(recovery, '/api/trainingsession/#train', /Method[\s\S]*TrainingSession\.train/);

  await page.goto(url + '/loading/validation/');
  const live = page.locator('[data-example="data/validate"]');
  await checkTip(live, '/api/dataset/', /Class[\s\S]*Dataset/);
  await checkTip(live, '/api/dataset/#open', /Method[\s\S]*Dataset\.open/);
  await checkTip(live, '/api/dataset/#assert_trainable-backend', /backend: bool/);
  const input = live.locator('.cm-content');
  const choices = page.locator('.cm-tooltip-autocomplete .cm-completionLabel');
  async function edit(text) {
    await input.click();
    await page.keyboard.press('ControlOrMeta+a');
    await page.keyboard.insertText(text);
    await page.keyboard.press('Control+Space');
    await choices.first().waitFor();
  }
  await edit('from dataset_fixer import Dat');
  assert((await choices.allTextContents()).every(name => name.startsWith('Dat')));
  await edit('import dataset_fixer as df\nx = df.Dataset.open("animals", deep=True, ');
  const names = await choices.allTextContents();
  assert(names.includes('workers') && !names.includes('deep') && !names.includes('location'));
  await page.keyboard.type('wor');
  await page.locator('.cm-tooltip-autocomplete [aria-selected=true]').filter({hasText:'workers'}).waitFor();
  // CodeMirror ignores completion keys for 75 ms after opening the menu.
  await page.waitForTimeout(100);
  await page.keyboard.press('Enter');
  assert.match(await input.innerText(), /workers=$/);
  await checkTip(live, '/api/dataset/#open-workers', /workers: int = 8/);
  await edit('import dataset_fixer as df\ndf.train(dataset, config=df.TrainingConfig(ep');
  assert.deepEqual(await choices.allTextContents(), ['epochs']);
  await page.waitForTimeout(100);
  await page.keyboard.press('Tab');
  assert.match(await input.innerText(), /epochs=$/);
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText('print(1)\nprint(2)');
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.press('Tab');
  assert.equal(await input.innerText(), '    print(1)\n    print(2)');
  await page.keyboard.press('Shift+Tab');
  assert.equal(await input.innerText(), 'print(1)\nprint(2)');
  await page.keyboard.press('Escape');
  await page.keyboard.press('Tab');
  assert(!await input.evaluate(el => el.contains(document.activeElement)));
  await edit('model = Mod');
  await choices.filter({hasText:/^Model$/}).click();
  assert.match(await input.innerText(), /from dataset_fixer import Model\s+model = Model/);
  await live.locator('[data-reset]').click();
  assert.equal(downloads, 0, 'Code documentation and completion must work before loading Python');
  console.log('Verified code tooltips, type colors, table widths and dataset-fixer completions.');

  // Check every distinct live program in the built pages, including the homepage.
  const cases = new Map();
  let chartRun = false;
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
      const block = page.locator(`[data-example="data/${name}"]`).first();
      const output = block.locator('pre[data-status]');
      const sample = await output.textContent();
      if (name === 'open') assert(sample, 'The opening example needs sample output');
      const run = block.locator('[data-run]');
      if (name === 'visualize' || name === 'api_repair') {
        if (!chartRun) assert.equal(chartRequests, 0, 'Plot renderer was not lazy');
        chartRun = true;
        const repair = name === 'api_repair';
        const path = repair ? '/figures/data/repair.png' : '/figures/data/annotations.png';
        const preview = block.locator('.plots img');
        assert.equal(await preview.getAttribute('src'), path);
        await preview.scrollIntoViewIfNeeded();
        await preview.evaluate(img => img.decode());
        assert.equal(await preview.evaluate(img => img.naturalWidth), repair ? 1804 : 1828);
      } else {
        assert(sample, `Missing initial output for ${name}`);
      }
      await run.click();
      await block.locator('pre:not([data-status=busy]):visible').waitFor({timeout:135000});
      const result = await output.innerText();
      assert.equal(await output.getAttribute('data-status'), 'done', result);
      assert.doesNotMatch(result, /TqdmMonitorWarning|Traceback/);
      // group_by is a Python lambda. Its fingerprint depends on the interpreter.
      const comparable = text => name === 'dry_run'
        ? text.replace(/^(Dataset 'animals__[\w-]+?__)[a-f0-9]{8}(?=__|')/, '$1…') : text;
      if (sample) assert.equal(comparable(await output.textContent()), comparable(sample));
      assert.match(result, expected[name]);
      console.log(`Verified browser example ${name}`);
      if (name === 'visualize' || name === 'api_repair') {
        assert(chartRequests > 0, 'Expected the plot renderer to load on demand');
        const plots = block.locator('.plots');
        const dimensions = () => plots.locator('img').evaluateAll(async images => Promise.all(
          images.map(async image => {
            await image.decode();
            const ctx = document.createElement('canvas').getContext('2d');
            ctx.drawImage(image, 0, 0, 200, 150);
            const pixels = ctx.getImageData(0, 0, 200, 150).data;
            const colors = new Set(new Uint32Array(pixels.buffer));
            if (colors.size < 500) throw new Error('Empty plot or missing photos');
            return [image.naturalWidth, image.naturalHeight];
          })
        ));
        assert.match(await plots.locator('a[download]').getAttribute('href'), /^blob:/);
        const editor = block.locator('.cm-content');
        if (name === 'api_repair') {
          await block.locator('[data-copy]').click();
          await block.locator('[data-copy]').filter({hasText:'Copied'}).waitFor();
          assert.match(await page.evaluate(() => navigator.clipboard.readText()),
            /Dataset\.open\("animals"\)[\s\S]*label\.write_text\([\s\S]*polygon_repair=/);
          const [[width, height]] = await dimensions();
          assert(width > 1700 && height > 1000);
          const code = await editor.innerText();
          await editor.fill(code.replace('polygon_repair=PolygonRepairConfig()', 'errors="skip"'));
          await run.click();
          await block.locator('pre[data-status=done]').waitFor();
          assert.match(await output.innerText(), /Fixed 0 Skipped 1/);
          assert((await dimensions())[0][0] < width);
          await block.locator('[data-reset]').click();
          assert.equal(await plots.locator('img').getAttribute('src'), '/figures/data/repair.png');
          assert.equal(await output.textContent(), sample);
          continue;
        }
        assert.deepEqual(await dimensions(), [[1828, 3008]]);
        await editor.fill('from dataset_fixer import Dataset' +
          '\ndataset = Dataset.open("animals")\nprint(dataset.classes)' +
          '\ndataset.visualize(samples=3, zoom=True)\ndataset.visualize(samples=1)');
        await run.click();
        await block.locator('pre[data-status=done]').waitFor();
        assert.match(await output.innerText(), /bird/);
        const sizes = await dimensions();
        assert.deepEqual(sizes[0], [1828, 782]);
        assert.equal(sizes.length, 2);
        assert(sizes[1][0] < sizes[0][0] && sizes[1][1] === sizes[0][1]);
        await block.locator('[data-reset]').click();
        assert.equal(await plots.isVisible(), true);
        assert.equal(await plots.locator('img').getAttribute('src'), '/figures/data/annotations.png');
        assert.match(await editor.innerText(), /dataset\.visualize\(\)/);
      }
      if (name === 'open') {
        const report = block.locator('.report');
        assert.match(await report.getAttribute('href'), /^blob:/);
        const dimensions = await report.locator('img').evaluate(async img => {
          await img.decode();
          return [img.naturalWidth, img.naturalHeight];
        });
        assert.equal(dimensions[0], 2400);
        assert(Math.abs(dimensions[1] - 2126) <= 4);
        await block.locator('.cm-content').fill('print("No report")');
        await run.click();
        await block.getByText('No report', {exact:true}).waitFor();
        assert.equal(await report.isVisible(), false);
        await block.locator('[data-reset]').click();
        assert.equal(await report.isVisible(), true);
        assert.equal(await output.textContent(), sample);
      }
      if (name === 'split') {
        const editor = block.locator('.cm-content');
        const split = await readFile(resolve(import.meta.dirname, '../examples/data/split.py'), 'utf8');
        await editor.fill(split + '\nprint(groups)');
        await run.click();
        await block.locator('pre[data-status=done]').waitFor();
        assert.match(await output.innerText(), /IMG-Liz-34/);
        assert(await output.evaluate(el => {
          el.scrollTop = el.scrollHeight;
          return el.scrollTop > 0 && el.scrollWidth <= el.clientWidth &&
            getComputedStyle(el).overflowY === 'auto';
        }), 'Long output must scroll inside the panel above the download links');
        await editor.fill("print('dataset' in globals())");
        await run.click();
        await block.getByText('False', {exact:true}).waitFor();
        await editor.fill('while True: pass');
        await run.click();
        await block.getByRole('button', {name:'Stop'}).click();
        await block.locator('[data-reset]').click();
        assert.match(await editor.innerText(), /dataset.split/);
        assert.equal(await output.textContent(), sample);
      }
    }
  }
  await page.goto(url + '/api/dataset/#open-a-dataset');
  const datasetLink = page.locator('main [data-syntax][data-api-path="/api/dataset/"]').first();
  await datasetLink.hover();
  await tip.waitFor();
  await page.evaluate(() => window.scrollBy(0, 3));
  await tip.waitFor({state:'hidden'});
  await tip.waitFor();
  assert.match(await tip.innerText(), /Class[\s\S]*Dataset/);
  await page.goto(url + '/training/train/');
  await page.getByRole('tab', {name:'RF-DETR'}).first().click();
  assert.equal(await page.locator('[role=tab][aria-selected=true]').getByText('RF-DETR').count(), 2);
  await page.goto(url + '/training/configure/');
  for (const [label, family] of [['RF-DETR', 'rfdetr'], ['YOLO', 'yolo']]) {
    if (family === 'yolo') await page.getByRole('tab', {name:label}).last().click();
    assert.equal(await page.getByRole('tab', {name:label, selected:true}).count(), 2);
    const preview = page.locator(`[data-example="models/preview_${family}"] img`);
    await preview.evaluate(img => { img.loading = 'eager'; return img.decode(); });
    assert(await preview.isVisible());
  }
  await page.getByRole('tab', {name:'RF-DETR'}).last().click();
  await page.goto(url + '/loading/formats/');
  await page.getByRole('tab', {name:'Semantic segmentation'}).click();
  await page.goto(url + '/plotting/datasets/');
  assert.equal(await page.getByRole('tab', {name:'Semantic segmentation'}).getAttribute('aria-selected'), 'true');
  // A page missing the preferred option shows a fallback without overwriting it.
  // Clicking that already-selected fallback must still update every open page.
  const second = await page.context().newPage();
  const selected = (target, name) => target.getByRole('tab', {name, exact:true, selected:true}).first().waitFor();
  await second.goto(url + '/exploration/transform/');
  await selected(second, 'Detection');
  await page.reload();
  await selected(page, 'Semantic segmentation');
  await second.getByRole('tab', {name:'POLO', exact:true}).click();
  await selected(page, 'POLO');
  await second.goto(url + '/exploration/split/');
  await second.getByRole('tab', {name:'Detection', exact:true}).click();
  await selected(page, 'Detection');
  await page.goto(url + '/training/train/');
  await selected(page, 'RF-DETR');
  await second.goto(url + '/training/configure/');
  await second.getByRole('tab', {name:'Identification', exact:true}).click();
  await selected(page, 'Identification');
  assert.equal(await page.getByRole('tab', {name:'Identification', selected:true}).count(), 2);
  await page.reload();
  await selected(page, 'Identification');
  await second.goto(url + '/loading/formats/');
  await selected(second, 'Detection');
  await second.close();
  const size = locator => locator.evaluate(el => {
    const {fontSize, fontWeight} = getComputedStyle(el);
    return [fontSize, fontWeight];
  });
  const sidebar = page.locator('.sidebar-content ul.top-level');
  assert.deepEqual(await size(sidebar.getByText('Get started', {exact:true})),
                   await size(sidebar.getByText('Loading / Validation', {exact:true}).first()));
  for (const [width, height] of [[390,844],[1400,900]]) {
    await page.setViewportSize({width,height});
    for (const path of ['loading/synthetic/', 'api/synthetic/generate/', 'exploration/inspect/']) {
      await page.goto(url + '/' + path);
      const result = page.locator('.example-result.paired').first();
      const image = result.locator('.example-plot img');
      await image.evaluate(img => { img.loading = 'eager'; return img.decode(); });
      assert(await image.evaluate(img => img.naturalHeight > img.naturalWidth * 2));
      const source = await result.locator('.example-source').boundingBox();
      const plot = await image.boundingBox();
      if (width === 390) {
        assert(plot.y >= source.y + source.height && plot.y < source.y + source.height + 24);
      } else {
        assert(plot.x >= source.x + source.width && plot.y < source.y + source.height);
      }
    }
    for (const path of ['','loading/validation/', 'training/train/', 'training/configure/', 'api/dataset/', 'plotting/predictions/', 'plotting/datasets/', 'integrations/wandb/', 'inference/models/', 'inference/compare/', 'api/model/']) {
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
