#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const usage = [
  'node cli.mjs BASE NEW [--threshold=5] [--min-samples=3] [--json] [--check]',
  'Use either two event CSV files or two Kineto profiles, encoded as UTF-8.',
  '--check exits 1 on regression, 3 on incomplete or noisy evidence, 2 on errors.',
].join('\n');

function cell(value) {
  // Keep data from becoming HTML, a Markdown link, or a second table cell.
  return value.replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/gu, ' ')
    .replace(/[&<>|\\*_\x60[\]~!]/gu, c => '&#' + c.codePointAt(0) + ';');
}

function number(x) {
  return x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(2) : x.toFixed(3);
}

function stats(s) {
  return s ? [number(s.median_us), number(s.mad_us), s.n].join(' / ') : '—';
}

function markdown(r) {
  const lines = [
    '# Kernel Delta',
    '',
    [r.format, r.matched + ' matched', r.regressions + ' slower',
      'threshold ' + r.threshold_pct + '%', 'min n ' + r.min_samples].join(' · '),
    '',
    '| Operator | Shape | Type | Device | Baseline µs (median / MAD / n) | Candidate µs (median / MAD / n) | Change | Status |',
    '|:--|:--|:--|:--|--:|--:|--:|:--|',
  ];
  for (const row of r.rows) {
    const { op, shape, dtype, device } = row.key;
    const pct = row.change_pct;
    const change = pct == null ? '—' : (pct > 0 ? '+' : '') + number(pct) + '%';
    const data = [op, shape, dtype, device].map(cell);
    lines.push('| ' + [...data, stats(row.baseline), stats(row.candidate),
      change, row.status].join(' | ') + ' |');
  }
  if (r.format === 'kineto') {
    lines.push('', 'Summed kernel durations per invocation. Ignored kernels (baseline / candidate) ' +
      r.ignored_baseline + ' / ' + r.ignored_candidate + '.');
  }
  return lines.join('\n');
}

async function main() {
  const { values, positionals } = parseArgs({
    options: {
      threshold: { type: 'string', default: '5' },
      'min-samples': { type: 'string', default: '3' },
      json: { type: 'boolean' }, check: { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
    },
    allowPositionals: true,
  });
  if (values.help) return console.log(usage);
  if (positionals.length !== 2) throw new Error(usage);
  const limit = Number(values.threshold);
  const minimum = Number(values['min-samples']);
  if (!/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(values.threshold) || !Number.isFinite(limit))
    throw new Error('Expected a nonnegative decimal percentage');
  if (!/^\d+$/.test(values['min-samples']) || minimum < 1 || minimum > 2147483647)
    throw new Error('Expected an integer sample count from 1 to 2147483647');
  const { analyze } = await import('./_build/js/release/build/bridge/bridge.js');
  const [a, b] = positionals.map(p => new TextDecoder('utf8', { fatal: true }).decode(readFileSync(p)));
  const report = JSON.parse(analyze(a, b, limit, minimum));
  if (report.error) throw new Error(report.error);
  console.log(values.json ? JSON.stringify(report, null, 2) : markdown(report));
  if (values.check) {
    if (report.regressions) process.exitCode = 1;
    else if (report.ignored_baseline || report.ignored_candidate ||
      report.rows.some(r => !['faster', 'stable'].includes(r.status))) process.exitCode = 3;
  }
}

main().catch(error => {
  console.error(error.code === 'ERR_MODULE_NOT_FOUND'
    ? 'Build the MoonBit bridge first with moon build --release --target js'
    : error.message.replace(/[\u0000-\u0009\u000b-\u001f\u007f-\u009f]/gu, ' '));
  process.exitCode = 2;
});
