import { JSDOM } from 'jsdom'; import fs from 'fs'; import path from 'path';
const dom = new JSDOM('<!DOCTYPE html><body></body>'); globalThis.window = dom.window; globalThis.document = dom.window.document;
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });
const mermaid = (await import('mermaid')).default; mermaid.initialize({ startOnLoad: false });
const dir = process.argv[2]; let n = 0, bad = 0;
for (const f of fs.readdirSync(dir).filter(x => x.endsWith('.md')).sort()) {
  const t = fs.readFileSync(path.join(dir, f), 'utf8');
  for (const m of t.matchAll(/```mermaid\n([\s\S]*?)```/g)) {
    n++; try { await mermaid.parse(m[1]); console.log('ok  ', f); } catch (e) { bad++; console.log('FAIL', f, String(e.message || e).slice(0, 300)); }
  }
}
console.log(`mermaid diagrams: ${n}, failed: ${bad}`); process.exit(bad ? 1 : 0);
