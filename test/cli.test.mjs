import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

const cli = (...args) => spawnSync(process.execPath, ['cli.mjs', ...args], {
  cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8',
});
const csv = ['examples/base.csv', 'examples/new.csv'];
const traces = ['examples/base.json', 'examples/new.json'];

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
