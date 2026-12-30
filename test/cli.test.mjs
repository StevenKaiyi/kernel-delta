import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { stridePair } from '../examples/stride.mjs';

const cli = (...args) => spawnSync(process.execPath, ['cli.mjs', ...args], {
  cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8',
});
const csv = ['examples/base.csv', 'examples/new.csv'];
const traces = ['examples/base.json', 'examples/new.json'];

function layoutFiles(t) {
  const dir = mkdtempSync(join(tmpdir(), 'kd-layout-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const write = includeStrides => stridePair({ includeStrides }).map((data, i) => {
    const path = join(dir, `${includeStrides}-${i}.json`);
    writeFileSync(path, data);
    return path;
  });
  return { known: write(true), missing: write(false) };
}

test('strides reveal a regression even though both pooled medians are 15', t => {
  const { known, missing } = layoutFiles(t);
  const pooled = cli(...missing, '--check', '--json');
  assert.equal(pooled.status, 0, pooled.stderr);
  const { rows } = JSON.parse(pooled.stdout);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].status, 'stable');
  assert.deepEqual(rows[0].baseline, { n: 6, median_us: 15, mad_us: 5 });
  assert.deepEqual(rows[0].candidate, { n: 6, median_us: 15, mad_us: 0 });

  const p = cli(...known, '--check', '--json');
  assert.equal(p.status, 1, p.stderr);
  const report = JSON.parse(p.stdout);
  assert.equal(report.matched, 2);
  assert.equal(report.regressions, 1);
  assert.deepEqual(report.rows.map(r => [r.key.shape, r.status, r.change_pct]).sort(), [
    ['[[64,64]] strides=[[1,64]]', 'faster', -25],
    ['[[64,64]] strides=[[64,1]]', 'slower', 50],
  ]);
});

test('one-sided stride metadata never produces a match or a percentage', t => {
  const { known, missing } = layoutFiles(t);
  for (const [a, b, knownSide] of [
    [known[0], missing[1], 'baseline'], [missing[0], known[1], 'candidate'],
  ]) {
    const p = cli(a, b, '--check', '--json');
    assert.equal(p.status, 3, p.stderr);
    const report = JSON.parse(p.stdout);
    assert.equal(report.matched, 0);
    assert.equal(report.regressions, 0);
    assert.equal(report.rows.length, 3);
    for (const row of report.rows) {
      const hasStrides = row.key.shape.includes('strides=');
      const removed = hasStrides === (knownSide === 'baseline');
      assert.equal(row.status, removed ? 'removed' : 'added');
      assert.equal(row[removed ? 'baseline' : 'candidate'].n, hasStrides ? 3 : 6);
      assert.equal(row[removed ? 'candidate' : 'baseline'], undefined);
      assert.equal(row.change_pct, undefined);
    }
  }
});

test('report regression and direction, independent of row order', () => {
  const p = cli(...csv, '--json', '--check');
  assert.equal(p.status, 1, p.stderr);
  const report = JSON.parse(p.stdout);
  assert.equal(report.matched, 2);
  assert.equal(report.regressions, 1);
  assert.deepEqual(report.rows.map(r => r.status).sort(), ['added','faster','removed','slower']);
  assert.equal(report.rows.find(r => r.status === 'slower').change_pct, 20);
  assert.equal(cli(...csv).status, 0);
});

test('check mode never hides missing or sparse samples', () => {
  assert.equal(cli(...csv, '--threshold=20', '--check').status, 3);
  assert.equal(cli(...traces, '--min-samples=4', '--check').status, 3);
});

test('decimal threshold boundary has a clean exit while a larger slowdown fails', t => {
  const dir = mkdtempSync(join(tmpdir(), 'kd-boundary-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const write = value => {
    const path = join(dir, value + '.csv');
    writeFileSync(path, 'op,shape,dtype,device,time,unit\n' +
      ('mish,3,float,gpu0,' + value + ',us\n').repeat(3));
    return path;
  };
  const base = write('1');
  for (const [time, code, status] of [
    ['1.05', 0, 'stable'], ['0.95', 0, 'stable'], ['1.050001', 1, 'slower'],
  ]) {
    const p = cli(base, write(time), '--check', '--json');
    assert.equal(p.status, code, p.stderr);
    assert.equal(JSON.parse(p.stdout).rows[0].status, status);
  }
});

test('ambiguous CPU or device identifiers fail without printing a report', t => {
  const dir = mkdtempSync(join(tmpdir(), 'kd-ids-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'trace.json');
  const cpu = { cat: 'cpu_op', ph: 'X', name: 'x', args: {
    'External id': 1, 'Input Dims': [[3]], 'Input type': ['float'],
  }};
  const gpu = { cat: 'kernel', ph: 'X', dur: 20, args: { device: 0, 'External id': 1 } };
  const partial = { cat: 'cpu_op', ph: 'X', name: 'y', args: { 'External id': '1' } };
  const device = { id: 0, name: 'A' };
  for (const [devices, events, pattern] of [
    [[device], [gpu, cpu, partial], /ambiguous CPU External id/],
    [[device, { id: '0', name: 'B' }], [gpu, cpu], /ambiguous device id/],
  ]) {
    writeFileSync(path, JSON.stringify({ deviceProperties: devices, traceEvents: events }));
    const p = cli(traces[0], path, '--check', '--json');
    assert.equal(p.status, 2);
    assert.equal(p.stdout, '');
    assert.match(p.stderr, /candidate:/);
    assert.match(p.stderr, pattern);
  }
});

test('sum kernel launches for each host invocation, exclude CPU durations', () => {
  const p = cli(...traces, '--check', '--json');
  assert.equal(p.status, 0, p.stderr);
  const [row] = JSON.parse(p.stdout).rows;
  assert.deepEqual(row.baseline, { n: 3, median_us: 20, mad_us: 0 });
  assert.equal(row.change_pct, -50);
});

test('reject mixed metrics, invalid control values and missing files', () => {
  for (const args of [[csv[0], traces[0]], [...csv, '--threshold='], [...csv, '--threshold=Infinity'],
    [...csv, '--min-samples=2147483648'], [...csv, '--min-samples=0'], ['missing', 'other']]) {
    const p = cli(...args);
    assert.equal(p.status, 2);
    assert.ok(p.stderr.length > 0);
    assert.equal(p.stdout, '');
  }
});

test('unmatched kernels invalidate a clean check', t => {
  const dir = mkdtempSync(join(tmpdir(), 'kd-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const profile = join(dir, 'orphan.json');
  const doc = { deviceProperties: [{ id: 0, name: 'Demo GPU' }], traceEvents: [
    {cat: 'cpu_op', ph: 'X', name: 'op', args: {'External id': 1, 'Input Dims': [[2]], 'Input type': ['float']}},
    ...[1,2].map(id => ({cat: 'kernel', ph: 'X', dur: 10, args: {device: 0, 'External id': id}})),
  ] };
  writeFileSync(profile, JSON.stringify(doc));
  const p = cli(profile, profile, '--min-samples=1', '--check');
  assert.equal(p.status, 3);
  assert.match(p.stdout, /1 \/ 1\./);
});

test('escape data that would break a table or inject HTML', t => {
  const dir = mkdtempSync(join(tmpdir(), 'kd-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'input.csv');
  writeFileSync(path, 'op,shape,dtype,device,time,unit\nA|B<img>,32,f16,chip,1,ns\n');
  const p = cli(path, path);
  assert.equal(p.status, 0);
  assert.match(p.stdout, /A&#124;B&#60;img&#62;/);
  assert.doesNotMatch(p.stdout, /<img>/);
});
