const katex = require('katex'); const fs = require('fs'); const path = require('path');
const dir = process.argv[2]; let total = 0, bad = 0; const errs = [];
for (const f of fs.readdirSync(dir).filter(x => x.endsWith('.md') && x !== '_Sidebar.md').sort()) {
  let t = fs.readFileSync(path.join(dir, f), 'utf8');
  t = t.replace(/```[\s\S]*?```/g, m => '\n'.repeat((m.match(/\n/g) || []).length));   // keep line numbers, drop code
  const lines = t.split('\n');
  // display math
  const disp = [...t.matchAll(/\$\$([\s\S]*?)\$\$/g)];
  for (const m of disp) { total++; try { katex.renderToString(m[1], { displayMode: true, throwOnError: true, strict: 'ignore' }); } catch (e) { bad++; errs.push(`${f}: DISPLAY ${m[1].slice(0, 60).replace(/\n/g, ' ')} -> ${e.message.slice(0, 120)}`); } }
  const rest = t.replace(/\$\$[\s\S]*?\$\$/g, ' ').replace(/`[^`\n]*`/g, ' ').replace(/\\\$/g, ' ');
  for (const m of rest.matchAll(/\$([^$\n]+)\$/g)) { total++; try { katex.renderToString(m[1], { throwOnError: true, strict: 'ignore' }); } catch (e) { bad++; errs.push(`${f}: INLINE ${m[1].slice(0, 70)} -> ${e.message.slice(0, 120)}`); } }
}
console.log(`equations checked: ${total}, failed: ${bad}`); errs.forEach(e => console.log('  ' + e)); process.exit(bad ? 1 : 0);
