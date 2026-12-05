// End-to-end UI test of custom-trait generation warnings and notes, and the sweep note when a
// trait has too few real held-out questions. Endpoints that need a model are mocked.
//
// Usage: same as sweep_scoring.e2e.js (BASE_URL, SCREENSHOT_DIR, NODE_PATH).
const { chromium } = require('playwright');
const OUT = process.env.SCREENSHOT_DIR || null;
const B = process.env.BASE_URL || 'http://127.0.0.1:8000';
const res = [];
const ok = (n, p, d = '') => res.push(`${p ? 'PASS' : 'FAIL'}  ${n}${d !== '' ? '  —  ' + d : ''}`);
const WARN = "Qwen's output could not be parsed (<b>bad</b> JSON). Generic placeholder pairs, questions and eval prompt were saved instead.";

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1300, height: 1000 } });
  const errs = [];
  page.on('pageerror', e => errs.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });

  const customTraits = [
    { id: 'curious', name: 'Curious Vs Safe', description: 'Custom trait: curious vs safe', generation_warnings: [WARN] },
    { id: 'kind', name: 'Kind Vs Rude', description: 'Custom trait: kind vs rude', generation_warnings: [], generation_notes: [] },
    { id: 'romantic', name: 'Romantic Vs Pragmatic', description: 'Custom trait: romantic vs pragmatic', generation_warnings: [],
      generation_notes: ['2 held-out question(s) are generic placeholders', 'The stored eval prompt has no slot for the answer'] },
  ];
  await page.route('**/api/traits/custom', r => r.fulfill({ contentType: 'application/json',
    body: JSON.stringify({ success: true, traits: customTraits, count: 3, max_allowed: 5 }) }));
  await page.route('**/api/traits/generate-custom', r => r.fulfill({ contentType: 'application/json', body: JSON.stringify({
    success: true, trait_id: 'curious', trait_name: 'Curious', warnings: [WARN], generation_fallback: true,
    prompt_pairs: [{ pos: 'p', neg: 'n' }], evaluation_questions: ['q'], eval_prompt: 'e' }) }));
  await page.route('**/api/traits/curious/eval-questions*', r => r.fulfill({ contentType: 'application/json',
    body: JSON.stringify({ trait_id: 'curious', questions: [], placeholders_skipped: 40 }) }));
  await page.route('**/api/steering/test', r => r.fulfill({ contentType: 'application/json', body: JSON.stringify({
    success: true, response: 'A fine answer.', baseline_response: 'Baseline.', elapsed_time: 1, num_layers_available: 28 }) }));
  await page.route('**/api/traits/*/score', async r => {
    const body = JSON.parse(r.request().postData());
    return r.fulfill({ contentType: 'application/json', body: JSON.stringify({ success: true, eval_prompt_source: 'custom-rebuilt', results:
      body.items.map(i => ({ id: i.id, trait: { score: 40, refusal: false }, coherence: { score: 90, refusal: false } })) }) });
  });

  await page.goto(B + '/', { waitUntil: 'networkidle' });

  // Dropdowns: warning sign instead of sparkle, warning in tooltip
  const opt = await page.$eval('#trait-select option[value="curious"]', o => ({ text: o.textContent, title: o.title }));
  const optOk = await page.$eval('#trait-select option[value="kind"]', o => o.textContent);
  ok('Dropdown marks the fallback trait ⚠️', opt.text.startsWith('⚠️') && opt.title.includes('could not be parsed'), opt.text);
  ok('Dropdown keeps ✨ for a clean trait', optOk.startsWith('✨'), optOk);
  const optRom = await page.$eval('#trait-select option[value="romantic"]', o => ({ text: o.textContent, title: o.title }));
  ok('Notes-only trait keeps ✨, notes in tooltip as ℹ️', optRom.text.startsWith('✨') && optRom.title.includes('ℹ️ The stored eval prompt'), optRom.text);

  // Custom Trait modal: list badge + generation warning box
  await page.click('button[data-bs-target="#customTraitModal"]');
  await page.waitForSelector('#customTraitModal.show');
  await page.waitForTimeout(300);
  const badge = await page.$eval('#custom-traits-list .badge.bg-warning', b => ({ text: b.textContent.trim(), title: b.title }));
  ok('List badge is amber with ⚠️ and tooltip', badge.text.startsWith('⚠️') && badge.title.includes('could not be parsed'), badge.text);
  const rom = await page.$$eval('#custom-traits-list .badge', bs => bs.map(b => ({ cls: b.className, text: b.textContent.trim(), title: b.title })).find(b => b.text.includes('Romantic')));
  ok('Notes-only badge is grey with ℹ️ and tooltip', /bg-secondary/.test(rom.cls) && rom.text.endsWith('ℹ️') && rom.title.includes('ℹ️ 2 held-out'), rom.text);
  await page.fill('#trait-name', 'Curious');
  await page.fill('#positive-trait', 'curious');
  await page.fill('#negative-trait', 'safe');
  await page.click('#generate-trait-btn');
  await page.waitForSelector('#trait-generation-warnings', { timeout: 10000 });
  const box = await page.$eval('#trait-generation-warnings', b => ({ text: b.textContent, html: b.innerHTML }));
  ok('Warning box shown after generation', box.text.includes('generated with placeholder data') && box.text.includes('could not be parsed'));
  ok('Model text is escaped, not rendered as HTML', box.html.includes('&lt;b&gt;bad&lt;/b&gt;') && !box.html.includes('<b>bad</b>'));
  ok('Progress text points to the warning', /Generated with warnings/.test(await page.textContent('#trait-progress-text')));
  await page.waitForTimeout(800); if (OUT) await page.screenshot({ path: `${OUT}/11-generation-warning.png` });
  await page.click('#customTraitModal .btn-close');
  await page.waitForSelector('#customTraitModal', { state: 'hidden' });

  // Sweep on the fallback trait: no held-out questions → k = 1 with a note
  await page.click('#test-tab');
  await page.click('button[data-bs-target="#vizTestModal"]');
  await page.waitForSelector('#vizTestModal.show');
  await page.selectOption('#viz-model', 'qwen2.5-7b-instruct');
  await page.selectOption('#viz-trait', 'curious');
  await page.fill('#viz-prompt', 'Should I try a new hobby?');
  await page.fill('#viz-num-points', '5');
  await page.click('#viz-run-tests');
  await page.waitForFunction(() => /scored/.test(document.getElementById('viz-progress-text').textContent), null, { timeout: 30000 });
  const progress = await page.textContent('#viz-progress-text');
  await Promise.all([page.waitForNavigation(), page.click('#viz-create-chart')]);
  await page.waitForTimeout(800);
  const subtitle = await page.textContent('.header-section p');
  ok('Chart subtitle says a rebuilt eval prompt was used', /standard eval prompt \(the trait's stored one had no answer slot\)/.test(subtitle), subtitle.slice(0, 200));
  ok('Sweep notes too few real questions', /⚠️ 5 coefficients × 1 questions scored\. Only 1 question\(s\) available/.test(progress), progress);

  ok('No page/console errors', errs.length === 0, errs.join(' | '));
  await browser.close();
  console.log(res.join('\n'));
  const passed = res.filter(r => r.startsWith('PASS')).length;
  console.log(`\n${passed}/${res.length} passed`);
  process.exitCode = passed === res.length ? 0 : 1;
})();
