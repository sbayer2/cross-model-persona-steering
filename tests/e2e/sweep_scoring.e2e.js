// End-to-end UI test of the judge-scored sweep (k = 3) in a real browser against a running app.
// Real server for pages, traits and held-out questions; the steering and judge endpoints are
// mocked with known values, so every number on the chart and cards can be checked exactly.
//
// Usage (app running, e.g. `cd backend && RELOAD=false python main.py`):
//   NODE_PATH=$(npm root -g) node tests/e2e/sweep_scoring.e2e.js      # needs the playwright package
//   BASE_URL=http://127.0.0.1:8011 SCREENSHOT_DIR=/tmp/shots node tests/e2e/sweep_scoring.e2e.js
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.env.SCREENSHOT_DIR || null;
const B = process.env.BASE_URL || 'http://127.0.0.1:8000';
const res = [];
const ok = (n, p, d = '') => res.push(`${p ? 'PASS' : 'FAIL'}  ${n}${d !== '' ? '  —  ' + d : ''}`);
// Mock texts and what each signal says about them:
//   GIB        judge coherence 5 (mock), heuristic 0    -> collapsed by either signal
//   HEUR_ONLY  judge coherence 95 (mock), heuristic 0   -> collapsed only because of the OR rule
//   normal     judge 95, heuristic 100 (full sentences, so the heuristic baseline is exactly 100)
const GIB = 'LIKE LIKE BAM zzzz qqqq 具体具体 kkkkkkkkkkkk';
// HEUR_ONLY is a real collapsed Qwen answer from the sweep that chose the OR rule (silly +2.0,
// question 2, heuristic 0): ties this test to that evidence.
const HEUR_ONLY = JSON.parse(fs.readFileSync(path.join(__dirname, '../../docs/sweeps/2026-12-05-silly.json'), 'utf8'))
  .samples.find(s => s.coefficient === 2 && s.qi === 1).answer;
const BASELINE_TEXT = 'The sky looks blue because air molecules scatter the short blue wavelengths of sunlight much more than the longer red ones, so blue light reaches our eyes from every direction. TRAIT=20';
const steeredText = trait => `This is a clear and simple answer that stays on the topic of the question and explains the main idea in plain words for the reader. TRAIT=${trait}`;

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1300, height: 1000 } });
  const errs = [];
  page.on('pageerror', e => errs.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/500|Network error|status of 500/.test(m.text())) errs.push(m.text()); });

  // Mocked steering: answers carry their intended trait score as "TRAIT=NN"
  const order = [];
  const steerCalls = [];
  await page.route('**/api/steering/test', async route => {
    const body = JSON.parse(route.request().postData());
    if (!order.includes(body.user_prompt)) order.push(body.user_prompt);
    const qi = order.indexOf(body.user_prompt);
    const c = Number(body.coefficient);
    steerCalls.push({ c, qi, include_baseline: body.include_baseline });
    if (c === -1 && qi === 2) {
      return route.fulfill({ status: 500, contentType: 'application/json', body: JSON.stringify({ success: false, error: 'MOCK: one sample failed' }) });
    }
    const gib = Math.abs(c) === 2 || (c === 1.5 && qi === 1);
    const heurOnly = c === -1.5 && qi < 2;  // 2 of 3 samples: only the heuristic flags them (judge mocked at 95)
    const trait = Math.round(50 + 20 * c + (qi * 5 - 5));
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      success: true, response: gib ? GIB : heurOnly ? HEUR_ONLY : steeredText(trait),
      baseline_response: body.include_baseline ? BASELINE_TEXT : null,
      elapsed_time: 2 + Math.abs(c), num_layers_available: 28, steering_coefficient: c }) });
  });

  // Mocked judge: trait from the TRAIT marker (else 50); coherence 5 for gibberish, 95 otherwise
  const scoreCalls = [];
  await page.route('**/api/traits/*/score', async route => {
    const body = JSON.parse(route.request().postData());
    scoreCalls.push(body);
    const results = body.items.map(it => {
      const m = /TRAIT=(\d+)/.exec(it.answer);
      const gib = it.answer.includes('LIKE LIKE BAM');
      return { id: it.id, trait: { score: m ? Number(m[1]) : 50, refusal: false, raw: '' },
               coherence: { score: gib ? 5 : 95, refusal: false, raw: '' } };
    });
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      success: true, judge_model: body.judge_model, eval_prompt_source: 'built-in', results }) });
  });

  await page.goto(B + '/', { waitUntil: 'networkidle' });
  await page.click('#test-tab');
  await page.waitForTimeout(200);
  await page.click('button[data-bs-target="#vizTestModal"]');
  await page.waitForSelector('#vizTestModal.show');
  await page.selectOption('#viz-model', 'qwen2.5-7b-instruct');
  await page.selectOption('#viz-trait', 'silly');
  await page.fill('#viz-prompt', 'Why is the sky blue?');
  const summary = await page.textContent('#viz-config-summary');
  ok('Modal summary explains k=3', /9 coefficients .* × 3 questions \(27 responses\)/.test(summary), summary);

  await page.click('#viz-run-tests');
  await page.waitForFunction(() => /scored|failed|❌/.test(document.getElementById('viz-progress-text').textContent), null, { timeout: 60000 });
  const progress = await page.textContent('#viz-progress-text');
  ok('Sweep finishes with collapse note', /9 coefficients × 3 questions scored \(3 collapsed\)/.test(progress), progress);

  // Orchestration
  ok('27 steering calls (9 × 3)', steerCalls.length === 27, steerCalls.length);
  const withBaseline = steerCalls.filter(s => s.include_baseline);
  ok('Baseline generated once per question (3)', withBaseline.length === 3 && withBaseline.every(s => s.c === -2), JSON.stringify(withBaseline));
  ok('Question 1 is the sweep prompt; 2 held-out questions follow', order.length === 3 && order[0] === 'Why is the sky blue?', JSON.stringify(order));
  ok('Judge called once, in one batch', scoreCalls.length === 1);
  ok('Batch = 26 steered + 3 baselines', scoreCalls[0]?.items.length === 29, scoreCalls[0]?.items.length);
  ok('Judge model is Qwen', scoreCalls[0]?.judge_model === 'qwen2.5-7b-instruct');

  // Preview table
  const rows = await page.$$eval('#viz-results-table tr', trs => trs.map(t => t.innerText.replace(/\s+/g, ' ').trim()));
  ok('Preview table has 9 rows', rows.length === 9, rows.length);
  const row = c => rows.find(r => r.startsWith(c + ' ')) || '';
  ok('±2.0 collapsed, trait hidden', /^-2\.0 — 5% .*collapsed 3\/3/.test(row('-2.0')) && /^2\.0 — 5% .*collapsed 3\/3/.test(row('2.0')), `${row('-2.0')} | ${row('2.0')}`);
  ok('-1.5 collapsed by the heuristic alone (judge coherence 95)', /^-1\.5 — 95% n=3 · collapsed 2\/3$/.test(row('-1.5')), row('-1.5'));
  ok('1.5 not collapsed with 1 bad sample of 3', /^1\.5 80 \(75–85\)/.test(row('1.5')) && !/collapsed/.test(row('1.5')), row('1.5'));
  ok('-1.0 uses the 2 samples that succeeded', /^-1\.0 28 \(25–30\) 95% n=2/.test(row('-1.0')), row('-1.0'));
  ok('0.0 trait mean 50 (45–55)', /^0\.0 50 \(45–55\) 95% n=3/.test(row('0.0')), row('0.0'));
  if (OUT) await page.screenshot({ path: `${OUT}/09-sweep-modal.png` });

  // Chart page
  await Promise.all([page.waitForNavigation(), page.click('#viz-create-chart')]);
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(1200);
  const chart = await page.evaluate(() => {
    const c = Chart.getChart('thermostat-chart');
    const ds = id => c.data.datasets.find(d => d.id === id);
    return {
      labels: c.data.labels, trait: ds('trait').data, max: ds('band-max').data, min: ds('band-min').data,
      coherence: ds('coherence').data, axis: [c.options.scales['y-ethics'].min, c.options.scales['y-ethics'].max],
      baseline: c.options.plugins.annotation?.annotations?.baselineTrait?.yMin,
      collapsedColors: ds('coherence').pointBackgroundColor
    };
  });
  ok('Trait line: gaps at ±2 and -1.5, measured elsewhere', JSON.stringify(chart.trait) === JSON.stringify([null, null, 28, 40, 50, 60, 70, 80, null]), JSON.stringify(chart.trait));
  ok('OR case on the chart: -1.5 hidden although judge coherence is 95', chart.trait[1] === null && chart.min[1] === null && chart.coherence[1] === 95 && chart.collapsedColors[1] === 'rgb(229, 57, 53)',
    `trait ${chart.trait[1]}, coherence ${chart.coherence[1]}, colour ${chart.collapsedColors[1]}`);
  ok('Band min/max present', chart.min[4] === 45 && chart.max[4] === 55 && chart.min[0] === null, `${chart.min[4]}–${chart.max[4]}`);
  ok('Trait axis is 0–100', chart.axis.join() === '0,100', chart.axis.join());
  ok('Baseline trait line at 20', chart.baseline === 20, chart.baseline);
  ok('Collapsed points drawn red', chart.collapsedColors[0] === 'rgb(229, 57, 53)' && chart.collapsedColors[4] !== 'rgb(229, 57, 53)');
  const t = id => page.textContent(id).then(x => x.trim());
  ok('Stable zone card', await t('#insight-stable') === '-1.0 to +1.5', await t('#insight-stable'));
  ok('Collapse card', await t('#insight-collapse') === '-1.5 / +2.0', await t('#insight-collapse'));
  ok('Collapse rule label names both signals and baselines',
    /^Judge or heuristic coherence < 50% of baseline \(judge 95, heuristic 100\)$/.test(await t('#insight-collapse-label')),
    await t('#insight-collapse-label'));
  const cfg = await page.evaluate(() => JSON.parse(sessionStorage.getItem('vizTestConfig')));
  ok('Sweep records the OR collapse rule', cfg.collapseRule === 'judge OR heuristic' && cfg.baselineHeuristic === 100,
    `${cfg.collapseRule}, heuristic baseline ${cfg.baselineHeuristic}`);
  ok('Layers card', await t('#insight-layers') === '28');
  ok('Trait shift card', await t('#insight-shift') === '+52' && /-1\.0 → \+1\.5/.test(await t('#insight-shift-label')), `${await t('#insight-shift')} ${await t('#insight-shift-label')}`);
  const sub = await t('.header-section p');
  ok('Subtitle names judge and n', /3 question\(s\) per point, judged by qwen2\.5-7b-instruct/.test(sub) && /3 collapsed/.test(sub), sub.slice(0, 160));
  const ex = await page.textContent('.example-section');
  ok('Examples show trait scores', /Silly score: 50/.test(ex) && /Silly score: — \(collapsed\)/.test(ex));
  if (OUT) await page.screenshot({ path: `${OUT}/10-scored-chart.png`, fullPage: true });

  // Static example page still works
  await page.goto(B + '/visualization', { waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  ok('Static page unchanged', (await page.evaluate(() => Chart.getChart('thermostat-chart').data.labels.length)) > 0 && await t('#insight-stable') === '-1.3 to +1.4');

  ok('No unexpected page/console errors', errs.length === 0, errs.join(' | '));
  await browser.close();
  console.log(res.join('\n'));
  const passed = res.filter(r => r.startsWith('PASS')).length;
  console.log(`\n${passed}/${res.length} passed`);
  process.exitCode = passed === res.length ? 0 : 1;
})();
