// node test.js — sentences from the grammar notes
const assert = require('assert');
global.LEXICON = undefined;
eval(require('fs').readFileSync(__dirname + '/data.js', 'utf8').replace('const LEXICON', 'global.LEXICON'));
const { index, toEnglish, toConlang, sentence } = require('./translate.js');
const ix = index(LEXICON);

const first = (r, i) => r[i].options.map(o => o.entry.en + (o.tags.length ? ' [' + o.tags.join(', ') + ']' : ''));
const has = (r, i, s) => assert(first(r, i).some(x => x.includes(s)), `token ${r[i].src}: ${JSON.stringify(first(r, i))} lacks "${s}"`);

let r = toEnglish(ix, 'Mi zūlka gləi.');
has(r, 0, 'I'); has(r, 1, 'book [object (-ka)]'); has(r, 2, 'read [past, 1st person]');
r = toEnglish(ix, 'Kapla ganos tonal');
has(r, 0, 'he/she'); has(r, 2, 'be [present, 3rd person]');
r = toEnglish(ix, 'zulka');            // no diacritics typed
has(r, 0, 'book [object (-ka)]');
r = toEnglish(ix, 'ku');               // homonym: both entries must show
has(r, 0, 'cook'); has(r, 0, 'good');
r = toEnglish(ix, 'tonpam');
has(r, 0, 'be [imperative, 2nd person]');

r = toConlang(ix, 'I read the books');
assert.deepStrictEqual(r[0].options[0].entry.w, 'mi');
assert(r[1].options.some(o => o.entry.w === 'glə'));
assert(r[3].options.some(o => o.entry.w === 'zūl'));
r = toConlang(ix, 'She was running');
assert(r[1].options.some(o => o.entry.w === 'ton'), JSON.stringify(r[1]));
assert(r[2].options.some(o => o.entry.w === 'pla'));
// whole-sentence English -> ours: conjugation + SOV order (expected forms from translation.md)
const eq = (en, want) => assert.strictEqual(sentence(ix, en), want);
eq('I ate the bread.', 'Mi ʼofāmka məi.');
eq('He is always at the horse farm.', 'Kapla snul kīsmo pābē bʼi tonal.');
eq('The other day, I went to the restaurant and purchased a large amount of food.', 'Pləga ŋoxāl, mi mixin ki lui kli blufaka glæm mu ʼax tlæsoi.');
eq('After the food, I was not hungry.', 'Mu omi, mi planblom nu toni.');
eq('I saw many different people.', 'Mi ŋā woka wēfe vezai.');
eq('She will see me.', 'Kapla dʼæ vezael.');
eq('We can not swim.', 'Blu esmiŋ nu dlāma.');
eq('I do not often see them.', 'Mi mə̄ semil nu vezaa.');
eq('I want to eat bread.', 'Mi ʼofāmka mə hæla.');
eq('We are going to drive our horses through the city today!', 'Blu kīsmoka plis sulo plānu gōvəne!');
eq('If you go to the market, buy bread.', 'Vol īs slidʼæf ki luam, ʼofāmka bʼalupam.');
// mini GPT in JS must reproduce the Python model (skipped until model/gpt.py export has run)
const fs = require('fs');
if (fs.existsSync(__dirname + '/model/weights.bin')) {
  const buf = fs.readFileSync(__dirname + '/model/weights.bin');
  const m = require('./model/model.js').fromBuffers(JSON.parse(fs.readFileSync(__dirname + '/model/weights.json', 'utf8')), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  assert.strictEqual(m.translate('The old horse will not eat the bread.'), 'Kīsmo ghūl ʼofāmka nu məel.');
}
console.log('ok');
