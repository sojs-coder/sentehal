// Template sentences so every lexicon word shows up in training, not just the ones Tatoeba happens to use.
// Usage: node tools/synth.js corpus.db [per_word=12]
const fs = require('fs'), path = require('path');
const { DatabaseSync } = require('node:sqlite');
const root = path.join(__dirname, '..');
eval(fs.readFileSync(path.join(root, 'data.js'), 'utf8').replace('const LEXICON', 'global.LEXICON'));
const { index, sentence } = require(path.join(root, 'translate.js'));
const ix = index(LEXICON);
const [dbPath, perWord = 12] = process.argv.slice(2);

// English forms; irregular pasts reuse the translator's table, read backwards
const PAST = { be: 'was', have: 'had', do: 'did', see: 'saw', go: 'went', eat: 'ate', run: 'ran', write: 'wrote', say: 'said',
  make: 'made', take: 'took', come: 'came', know: 'knew', think: 'thought', get: 'got', give: 'gave', find: 'found',
  tell: 'told', feel: 'felt', buy: 'bought', sit: 'sat', meet: 'met', leave: 'left', bring: 'brought', keep: 'kept',
  begin: 'began', drive: 'drove', speak: 'spoke', hear: 'heard', stand: 'stood', send: 'sent', spend: 'spent',
  build: 'built', lose: 'lost', pay: 'paid', hold: 'held', become: 'became', drink: 'drank', swim: 'swam', sing: 'sang',
  throw: 'threw', grow: 'grew', fly: 'flew', forget: 'forgot', win: 'won', sleep: 'slept', teach: 'taught',
  catch: 'caught', fight: 'fought', wear: 'wore', choose: 'chose', break: 'broke', fall: 'fell', mean: 'meant',
  understand: 'understood', read: 'read', put: 'put', cut: 'cut', hit: 'hit', let: 'let' };
const past = v => PAST[v] || (/e$/.test(v) ? v + 'd' : /[^aeiou]y$/.test(v) ? v.slice(0, -1) + 'ied' : v + 'ed');
const third = v => /(s|sh|ch|x|o)$/.test(v) ? v + 'es' : /[^aeiou]y$/.test(v) ? v.slice(0, -1) + 'ies' : v + 's';

const R = a => a[Math.floor(Math.random() * a.length)];
const SUBJ = [['I', v => v], ['you', v => v], ['we', v => v], ['they', v => v], ['he', third], ['she', third], ['the farmer', third], ['my friend', third]];
const NOUNS = ['dog', 'book', 'bread', 'house', 'friend', 'city', 'horse', 'food'], ADJS = ['big', 'good', 'new', 'old', 'bad'];
const cap = s => s[0].toUpperCase() + s.slice(1);

const T = {
  verb: v => { const [s, f] = R(SUBJ); return R([
    `${cap(s)} ${f(v)}.`, `${cap(s)} ${past(v)}.`, `${cap(s)} will ${v}.`, `${cap(s)} did not ${v}.`, `${cap(s)} can ${v}.`,
    `${cap(s)} must ${v}.`, `${cap(v)}!`, `${cap(s)} ${past(v)} the ${R(NOUNS)}.`, `${cap(s)} will ${v} the ${R(NOUNS)}.`,
    `${cap(s)} want to ${v}.`.replace(/(he|she|farmer|friend) want/, '$1 wants')]); },
  noun: n => R([`I see the ${n}.`, `The ${n} is ${R(ADJS)}.`, `We have a ${n}.`, `The ${n} was here.`, `They will buy the ${n}.`,
    `She has a ${R(ADJS)} ${n}.`, `I do not want the ${n}.`, `Where is the ${n}?`, `The ${n} is in the house.`]),
  adj: a => R([`The ${R(NOUNS)} is ${a}.`, `I see a ${a} ${R(NOUNS)}.`, `They were ${a}.`, `We will be ${a}.`, `It is not ${a}.`]),
  adv: a => R([`I go ${a}.`, `He reads ${a}.`, `They ${a} ate the bread.`, `We will walk ${a}.`]),
  prep: p => R([`The dog is ${p} the house.`, `I walked ${p} the city.`, `She put the book ${p} the house.`]),
};

const kind = c => /modal/.test(c) ? null : /\bverb\b/.test(c) ? 'verb' : /noun/.test(c) ? 'noun' : /adj/.test(c) ? 'adj'
  : /adverb/.test(c) ? 'adv' : /prep/.test(c) ? 'prep' : null;
const db = new DatabaseSync(dbPath);
db.exec('CREATE TABLE IF NOT EXISTS pairs (id INTEGER PRIMARY KEY, source TEXT, en TEXT, sentehal TEXT, UNIQUE(source, en))');
db.exec("DELETE FROM pairs WHERE source = 'synth'");
const ins = db.prepare("INSERT OR IGNORE INTO pairs (source, en, sentehal) VALUES ('synth', ?, ?)");
let made = 0, words = 0;
db.exec('BEGIN');
for (const e of LEXICON) {
  const k = kind(e.c);
  // ponytail: one-word glosses only; "feeling of getting into bed..." can't drop into a template
  const g = e.en.toLowerCase().replace(/\([^)]*\)/g, '').split(/[\/,;]/)[0].trim().replace(/^to /, '');
  if (!k || !/^[a-z-]+$/.test(g)) continue;
  words++;
  for (let i = 0; i < perWord * 3 && i < 60; i++) {   // more tries than needed: duplicates and misses are skipped
    const en = T[k](g), out = sentence(ix, en);
    if (out.includes('?') && !en.endsWith('?')) continue;
    if (/\?[a-z]/.test(out) || !out.toLowerCase().includes(e.w.toLowerCase())) continue;   // must actually use this word
    made += ins.run(en, out).changes;
  }
}
db.exec('COMMIT');
console.log(`synth: ${made} pairs from ${words} lexicon words`);
