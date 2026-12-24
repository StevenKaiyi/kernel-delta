// Optional integration test. CI uses Chrome from the GitHub runner.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { copyFileSync, mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';

test('the standalone report works offline, including the stride comparison', async t => {
  // Copy only the HTML, so a relative link to the build tree cannot help.
  const dir = mkdtempSync(join(tmpdir(), 'kd-web-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const pagePath = join(dir, 'Kernel Delta.html');
  copyFileSync('_build/kernel-delta.html', pagePath);
  const browser = await chromium.launch({ channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ offline: true });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', req => {
    if (/^https?:/.test(req.url())) errors.push(req.url());
  });
  await page.goto(pathToFileURL(pagePath).href);
  const rows = page.locator('#rows tr');
  const statuses = async () => (await rows.locator('td:last-child').allTextContents()).sort();
  await rows.first().waitFor();
  assert.deepEqual(await statuses(), ['变快', '变慢', '新增', '缺失'].sort());
  await page.locator('#pct').fill('20');
  assert.deepEqual(await statuses(), ['稳定', '稳定', '新增', '缺失'].sort());
  await page.locator('#pct').fill('5');
  await page.locator('#trace').click();
  await page.locator('#min').fill('4');
  assert.deepEqual(await statuses(), ['样本不足']);
  await page.locator('#min').fill('3');
  assert.deepEqual(await statuses(), ['变快']);

  await page.locator('#stride').click();
  assert.match(await page.locator('#source').innerText(), /合成计时/);
  assert.deepEqual(await statuses(), ['变快', '变慢'].sort());
  assert.deepEqual((await rows.locator('td:nth-child(5)').allTextContents()).sort(), ['+50%', '-25%']);
  await page.locator('#split').uncheck();
  assert.deepEqual(await statuses(), ['稳定']);
  const medians = rows.locator('td:nth-child(3), td:nth-child(4)');
  assert.deepEqual(await medians.evaluateAll(cells => cells.map(c => c.firstChild.textContent)), ['15', '15']);
  assert.deepEqual(await medians.locator('small').allTextContents(), ['n 6 · MAD 5', 'n 6 · MAD 0']);
  await page.locator('#split').check();
  for (const width of [1280, 1024, 768, 320, 390]) {
    await page.setViewportSize({ width, height: 900 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.equal(await page.locator('#min').evaluate(input => input.offsetWidth <= input.parentElement.offsetWidth), true);
    assert.equal(await rows.count(), 2);
  }

  // An uploaded pair must replace the demo and hide its layout switch.
  await page.locator('summary').click();
  await page.locator('#before').setInputFiles('examples/base.json');
  await page.locator('#after').setInputFiles('examples/new.json');
  await page.locator('#load').click();
  await page.getByText('base.json → new.json').waitFor();
  assert.equal(await page.locator('#split').isVisible(), false);
  assert.deepEqual(await statuses(), ['变快']);
  await page.locator('#events').click();
  assert.equal(await rows.count(), 4);
  assert.deepEqual(errors, []);
});
