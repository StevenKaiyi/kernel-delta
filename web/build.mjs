import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { stridePair } from '../examples/stride.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const read = name => readFileSync(join(root, name), 'utf8');
const bridge = read('_build/js/release/build/bridge/bridge.js');
if (/<\/script/i.test(bridge) || !bridge.includes(' as analyze')) {
  throw new Error('Expected a self-contained JavaScript module exporting analyze');
}
const pair = ext => ['base', 'new'].map(n => read('examples/' + n + '.' + ext));
const data = {
  events: pair('csv'),
  trace: pair('json'),
  stride: stridePair(),
  pooled: stridePair({ includeStrides: false }),
};
const embedded = JSON.stringify(data).replaceAll('<','\\u003c');
const html = read('web/view.html').replace('/* BUNDLE */', () =>
  'const examples = ' + embedded + ';\n' +
  'const {analyze} = await import("data:text/javascript;base64,' +
  Buffer.from(bridge).toString('base64') + '");');
mkdirSync(join(root, '_build'), { recursive: true });
writeFileSync(join(root, '_build/kernel-delta.html'), html);
console.log('Open _build/kernel-delta.html in a current browser.');
