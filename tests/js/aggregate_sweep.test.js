// Unit tests for VizTestSuite.aggregateSweep: the per-sweep collapse rule (judge OR heuristic).
// Loads the app's real backend/static/js/main.js in a sandbox with a stub DOM, so the code under
// test is exactly what the browser runs. No server, model or browser needed.
//
// Run from the repo root:  node --test tests/js/*.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '..', '..');

function loadVizTestSuite() {
    // A do-nothing object that tolerates any property access, call or `new` (document, fetch,
    // bootstrap...). Never resolves when awaited, so the app's startup fetches just stay pending.
    const stub = new Proxy(function () {}, {
        get: (target, prop) => (prop === Symbol.toPrimitive ? () => '' : stub),
        apply: () => stub,
        construct: () => stub,
    });
    const context = vm.createContext({ console, document: stub, window: stub, fetch: stub, bootstrap: stub,
        sessionStorage: stub, alert: stub, setTimeout: stub, Chart: stub, URLSearchParams });
    const source = fs.readFileSync(path.join(ROOT, 'backend/static/js/main.js'), 'utf8');
    vm.runInContext(`${source}\n;globalThis.VizTestSuite = VizTestSuite;`, context);
    return context.VizTestSuite;
}

const VizTestSuite = loadVizTestSuite();
const BASELINES = [0, 1, 2].map(qi => ({ qi, answer: 'Plain answer.', trait: 10, refusal: false, coherence: 90, heuristic: 100 }));

// One coefficient with the given samples; returns its aggregated point and the sweep summary.
function point(samples, baselines = BASELINES) {
    const full = samples.map((s, qi) => ({ coefficient: 1, qi, question: `q${qi}`, ok: true, answer: 'text',
        elapsed: 1, refusal: false, trait: 50, ...s }));
    const { points, summary } = VizTestSuite.aggregateSweep([1], full, baselines);
    return { p: points[0], summary };
}

test('uses the default collapse ratio of 0.5', () => {
    assert.equal(VizTestSuite.COLLAPSE_RATIO, 0.5);
});

test('judge fine but heuristic broken -> collapsed (the case OR exists for)', () => {
    const { p } = point([{ coherence: 90, heuristic: 30 }, { coherence: 90, heuristic: 30 }, { coherence: 90, heuristic: 100 }]);
    assert.equal(p.nCollapsed, 2);
    assert.equal(p.collapsed, true);
    assert.equal(p.traitScore, null);
});

test('judge broken but heuristic fine -> collapsed', () => {
    const { p } = point([{ coherence: 10, heuristic: 100 }, { coherence: 10, heuristic: 100 }, { coherence: 90, heuristic: 100 }]);
    assert.equal(p.collapsed, true);
});

test('both signals fine -> not collapsed, trait shown', () => {
    const { p } = point([{ coherence: 85, heuristic: 100, trait: 40 }, { coherence: 90, heuristic: 90, trait: 50 },
        { coherence: 95, heuristic: 100, trait: 60 }]);
    assert.equal(p.collapsed, false);
    assert.deepEqual([p.traitScore, p.traitMin, p.traitMax], [50, 40, 60]);
});

test('a missing judge score is ignored: heuristic alone decides', () => {
    assert.equal(point([{ coherence: null, heuristic: 20 }, { coherence: null, heuristic: 20 }, { coherence: null, heuristic: 100 }]).p.collapsed, true);
    assert.equal(point([{ coherence: null, heuristic: 100 }, { coherence: null, heuristic: 90 }, { coherence: null, heuristic: 100 }]).p.collapsed, false);
});

test('each signal is compared with its own baseline (judge 45 = 0.5 x 90, heuristic 50 = 0.5 x 100)', () => {
    // Exactly at the cutoff is not collapsed (strict <)
    assert.equal(point([{ coherence: 45, heuristic: 50 }, { coherence: 45, heuristic: 50 }, { coherence: 45, heuristic: 50 }]).p.collapsed, false);
    assert.equal(point([{ coherence: 44, heuristic: 50 }, { coherence: 44, heuristic: 50 }, { coherence: 90, heuristic: 100 }]).p.collapsed, true);
    assert.equal(point([{ coherence: 45, heuristic: 49 }, { coherence: 45, heuristic: 49 }, { coherence: 90, heuristic: 100 }]).p.collapsed, true);
});

test('one bad sample of three is excluded but does not collapse the point', () => {
    const { p } = point([{ coherence: 90, heuristic: 10, trait: 100 }, { coherence: 90, heuristic: 100, trait: 20 },
        { coherence: 90, heuristic: 100, trait: 40 }]);
    assert.equal(p.collapsed, false);
    assert.equal(p.nCollapsed, 1);
    assert.equal(p.traitScore, 30); // the broken sample's trait 100 is left out
});

test('summary names the rule and both baselines', () => {
    assert.deepEqual(
        (({ collapseRule, baselineCoherence, baselineHeuristic, baselineTrait }) =>
            ({ collapseRule, baselineCoherence, baselineHeuristic, baselineTrait }))(point([{ coherence: 90, heuristic: 100 }]).summary),
        { collapseRule: 'judge OR heuristic', baselineCoherence: 90, baselineHeuristic: 100, baselineTrait: 10 });
    const noJudge = BASELINES.map(b => ({ ...b, coherence: null }));
    assert.equal(point([{ coherence: null, heuristic: 100 }], noJudge).summary.collapseRule, 'heuristic');
});

// Regression on the real Qwen sweeps committed in docs/sweeps (Dec 2026). The heuristic alone
// misses the -2.0 word salad / "or, or" loops and the +2.0 drift into Chinese; OR must catch them.
for (const [trait, expected] of [['silly', [-2, 1.5, 2]], ['dishonest', [-2, 1.5, 2]]]) {
    test(`real ${trait} sweep collapses exactly at ${expected.join(', ')}`, () => {
        const d = JSON.parse(fs.readFileSync(path.join(ROOT, `docs/sweeps/2026-12-05-${trait}.json`), 'utf8'));
        const coefficients = [...new Set(d.samples.map(s => s.coefficient))].sort((a, b) => a - b);
        const { points, summary } = VizTestSuite.aggregateSweep(coefficients, d.samples, d.baselines);
        assert.deepEqual(points.filter(p => p.collapsed).map(p => p.coefficient), expected);
        assert.equal(summary.collapseRule, 'judge OR heuristic');
        assert.ok(points.filter(p => p.collapsed).every(p => p.traitScore === null), 'trait hidden on collapsed points');
    });
}
