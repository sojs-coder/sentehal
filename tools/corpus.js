// Script text files -> sqlite table of (source, English sentence, Sentəhal translation).
// Sentences with any word the lexicon can't translate directly are dropped.
// Usage: node tools/corpus.js out.db script1.txt [script2.txt ...]
const fs = require('fs'), path = require('path');
const { DatabaseSync } = require('node:sqlite');
const root = path.join(__dirname, '..');
eval(fs.readFileSync(path.join(root, 'data.js'), 'utf8').replace('const LEXICON', 'global.LEXICON'));
const { index, sentence } = require(path.join(root, 'translate.js'));
const ix = index(LEXICON);

const [dbPath, ...files] = process.argv.slice(2);
if (!dbPath || !files.length) { console.error('usage: node tools/corpus.js out.db script.txt ...'); process.exit(1); }
const db = new DatabaseSync(dbPath);
db.exec('CREATE TABLE IF NOT EXISTS pairs (id INTEGER PRIMARY KEY, source TEXT, en TEXT, sentehal TEXT, UNIQUE(source, en))');
const ins = db.prepare('INSERT OR IGNORE INTO pairs (source, en, sentehal) VALUES (?, ?, ?)');

// ponytail: screenplay cleanup is line-based: drops ALL-CAPS lines (character names, INT./EXT. headings) and
// (parentheticals). Prose-style scripts with names inline ("BARRY: Hi") keep only the text after the colon.
function sentences(text) {
  const body = text.split(/\r?\n/).map(l => l.trim())
    .filter(l => l && !(/[A-Z]/.test(l) && l === l.toUpperCase()))
    .map(l => l.replace(/^[A-Z][A-Z .'-]+:\s*/, '').replace(/\([^)]*\)/g, ''))
    .join(' ');
  return (body.match(/[^.!?]+[.!?]+/g) || []).map(s => s.replace(/\s+/g, ' ').trim()).filter(s => /[a-z]/i.test(s));
}

// names: words capitalized mid-sentence far more often than lowercase (Luke, Artoo-Detoo, Tom)
const texts = files.map(f => sentences(fs.readFileSync(f, 'utf8')));
const lower = new Map(), caps = new Map(), inc = (m, k) => m.set(k, (m.get(k) || 0) + 1);
for (const s of texts.flat()) for (const [i, w] of (s.match(/[A-Za-z]+(?:-[A-Za-z]+)*/g) || []).entries()) {
  if (/^[A-Z][a-z]/.test(w) && i > 0) inc(caps, w.toLowerCase());
  else if (/^[a-z]/.test(w)) inc(lower, w);
}
// ponytail: 20:1 ratio is a guess; "Tom" is lowercase 15 times in 2M Tatoeba sentences
const names = new Set([...caps].filter(([w, n]) => n > 20 * (lower.get(w) || 0)).map(([w]) => w));

const missing = new Map();
for (const [fi, f] of files.entries()) {
  const src = path.basename(f), all = texts[fi];
  let kept = 0;
  db.exec('BEGIN');
  for (const en of all) {
    const out = sentence(ix, en, names);
    const miss = out.match(/\?[a-z-]+/g);
    if (miss) { for (const m of miss) missing.set(m.slice(1), (missing.get(m.slice(1)) || 0) + 1); continue; }
    kept += ins.run(src, en, out).changes;
  }
  db.exec('COMMIT');
  console.log(`${src}: ${all.length} sentences, ${kept} kept, ${all.length - kept} dropped (unknown word or duplicate)`);
}
const total = db.prepare('SELECT COUNT(*) n FROM pairs').get().n;
console.log(`${dbPath}: ${total} pairs total`);
console.log('most common missing words:', [...missing].sort((a, b) => b[1] - a[1]).slice(0, 15).map(([w, n]) => `${w} ${n}`).join(', '));
