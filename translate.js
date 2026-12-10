// Word-by-word translator. Shows every candidate; doesn't resolve homonyms or reorder words.
// Affixes per grammar notes: verb + (i|a|e = past|present|future | pa = imperative) + (∅|m|l = 1st|2nd|3rd person),
// noun + ka = accusative.

const APOS = /['’`]/g;
const norm = s => s.normalize('NFC').toLowerCase().replace(APOS, 'ʼ');
// fallback for people typing without diacritics: zul -> zūl, bal -> bʼal
const fold = s => norm(s).normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/ʼ/g, '').replace(/ǣ/g, 'æ');

const TENSE = { i: 'past', a: 'present', e: 'future', pa: 'imperative' };
const PERSON = { '': '1st person', m: '2nd person', l: '3rd person' };

function index(lex) {
  const exact = new Map(), folded = new Map(), en = new Map();
  const add = (m, k, v) => { if (!m.has(k)) m.set(k, []); if (!m.get(k).includes(v)) m.get(k).push(v); };
  for (const e of lex) {
    add(exact, norm(e.w), e);
    add(folded, fold(e.w), e);
    for (const g of glossKeys(e.en)) add(en, g, e);
  }
  return { exact, folded, en };
}

// "he/she" -> ["he/she","he","she"]; "to run (fast)" -> ["to run (fast)","run","to run"]
function glossKeys(gloss) {
  const g = gloss.toLowerCase().trim();
  const keys = new Set([g]);
  const noParen = g.replace(/\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();
  for (const part of noParen.split(/\s*(?:\/|,|;|\bor\b)\s*/)) {
    const p = part.trim();
    if (!p) continue;
    keys.add(p);
    keys.add(p.replace(/^(to|a|an|the)\s+/, ''));
  }
  return [...keys].filter(Boolean);
}

const isVerb = e => /\bverb\b/.test(e.c); // "adverb" has no word boundary before "verb"

// ---------- ours -> English ----------
function parses(ix, token) {
  const out = [];
  const push = (e, tags, stem) => {
    // dedupe by entry object, not spelling: homonyms share a spelling
    if (!out.some(o => o.entry === e && o.tags.join() === tags.join())) out.push({ entry: e, tags, stem });
  };
  for (const [map, key] of [[ix.exact, norm], [ix.folded, fold]]) {
    const t = key(token);
    for (const e of map.get(t) || []) push(e, [], t);
    // noun + ka
    if (t.endsWith('ka')) for (const e of map.get(t.slice(0, -2)) || []) if (!isVerb(e)) push(e, ['object (-ka)'], t.slice(0, -2));
    // verb + mood/tense + agreement
    for (const tense of ['pa', 'i', 'a', 'e']) for (const agr of ['', 'm', 'l']) {
      const suf = tense + agr;
      if (t.length <= suf.length || !t.endsWith(suf)) continue;
      const stem = t.slice(0, -suf.length);
      for (const e of map.get(stem) || []) if (isVerb(e)) push(e, [TENSE[tense], PERSON[agr]], stem);
    }
    if (out.length) break; // only fall back to diacritic-insensitive match when nothing exact
  }
  return out;
}

function toEnglish(ix, text) {
  return tokenize(text).map(tok => tok.punctuation ? tok : ({ src: tok, options: parses(ix, tok) }));
}

// ---------- English -> ours ----------
const IRREG = { am: 'be', is: 'be', are: 'be', was: 'be', were: 'be', been: 'be', being: 'be',
  has: 'have', had: 'have', did: 'do', does: 'do', me: 'i', my: 'i', mine: 'i', him: 'he', his: 'he', her: 'she',
  us: 'we', our: 'we', them: 'they', their: 'they', saw: 'see', seen: 'see', went: 'go', gone: 'go', ate: 'eat',
  eaten: 'eat', ran: 'run', wrote: 'write', written: 'write', read: 'read', said: 'say', made: 'make', took: 'take',
  came: 'come', knew: 'know', thought: 'think', got: 'get', gave: 'give', found: 'find', told: 'tell', felt: 'feel',
  children: 'child', men: 'man', women: 'woman', people: 'person', mice: 'mouse', feet: 'foot', teeth: 'tooth' };

// English words with no lexicon entry -> the nearest gloss that has one (user's choices)
const SYN = { hey: 'hello', all: 'every', master: 'parent', right: 'correct', yeah: 'yes', force: 'magical', should: 'must' };

// English words the grammar notes say not to translate
const DROP = { the: 'no articles', a: 'no articles', an: 'no articles', there: 'existence uses ton, no "there"',
  to: 'infinitive = bare verb root' };

// ponytail: crude suffix-stripping, not a real lemmatizer; misses many irregulars (add to IRREG as found)
function lemmas(w) {
  const c = new Set([w]);
  if (IRREG[w]) c.add(IRREG[w]);
  const rules = [[/'s$/, ''], [/ies$/, 'y'], [/ied$/, 'y'], [/es$/, ''], [/s$/, ''], [/ed$/, ''], [/ed$/, 'e'],
    [/d$/, ''], [/ing$/, ''], [/ing$/, 'e'], [/(.)\1(ed|ing)$/, '$1'], [/ly$/, ''], [/er$/, ''], [/est$/, '']];
  for (const [re, rep] of rules) if (re.test(w)) c.add(w.replace(re, rep));
  if (!IRREG[w]) c.delete('be');   // "bees" is not a form of "be"; real forms of "be" are all in IRREG
  for (const x of [...c]) if (SYN[x]) c.add(SYN[x]);
  return [...c];
}

function toConlang(ix, text) {
  const words = text.toLowerCase().match(/[a-z]+(?:'[a-z]+)?|[^\s\p{L}\p{M}]+/giu) || [];
  const out = [];
  for (let i = 0; i < words.length;) {
    if (!/^[a-z]/i.test(words[i])) {
      out.push({ src: words[i], punctuation: true });
      i++;
      continue;
    }
    let hit = null;
    for (let n = Math.min(5, words.length - i); n >= 2 && !hit; n--) {   // multi-word glosses first
      if (words.slice(i, i + n).some(w => !/^[a-z]/i.test(w))) continue;
      const phrase = words.slice(i, i + n).join(' ');
      if (ix.en.has(phrase)) hit = { src: phrase, n, options: ix.en.get(phrase).map(e => ({ entry: e, tags: [] })) };
    }
    if (!hit && DROP[words[i]] && !ix.en.has(words[i])) hit = { src: words[i], n: 1, options: [], note: DROP[words[i]] };
    if (!hit) {
      const w = words[i];
      const opts = [];
      for (const l of lemmas(w)) for (const e of ix.en.get(l) || []) if (!opts.some(o => o.entry === e)) opts.push({ entry: e, tags: l === w ? [] : ['≈ ' + l] });
      if (!opts.length && w.length > 2) {   // loose: word appears somewhere in a longer gloss
        const re = new RegExp('\\b' + w + '\\b');
        for (const [g, es] of ix.en) if (re.test(g)) for (const e of es) if (!opts.some(o => o.entry === e)) opts.push({ entry: e, tags: ['in: "' + e.en + '"'] });
        opts.splice(8);
      }
      hit = { src: w, n: 1, options: opts };
    }
    out.push(hit);
    i += hit.n;
  }
  return out;
}

// ---------- English -> ours, whole sentences: conjugate + reorder ----------
// Rules (grammar notes): SOV, adjectives after the noun, prepositions after their object, no articles,
// verb = root + tense (i/a/e/pa) + person (∅/m/l), object noun + ka.
// Conventions (memory/translation.md): modal takes the ending with the bare verb before it; -ka on the head noun
// only; pronouns stay bare except dʼæ "me"; possessives dropped; determiners before the noun; nu right before the
// conjugated word; infinitive verbs go bare before the main verb.
// ponytail: heuristic tagger, no real parser. Relative clauses, questions and passives come out word-for-word in
// SOV order; extend the word lists below as cases turn up.
const PAST_IRREG = { was: 'be', were: 'be', had: 'have', did: 'do', saw: 'see', went: 'go', ate: 'eat', ran: 'run',
  wrote: 'write', said: 'say', made: 'make', took: 'take', came: 'come', knew: 'know', thought: 'think', got: 'get',
  gave: 'give', found: 'find', told: 'tell', felt: 'feel', bought: 'buy', sat: 'sit', met: 'meet', left: 'leave',
  brought: 'bring', kept: 'keep', began: 'begin', drove: 'drive', spoke: 'speak', heard: 'hear', stood: 'stand',
  sent: 'send', spent: 'spend', built: 'build', lost: 'lose', paid: 'pay', held: 'hold', became: 'become',
  drank: 'drink', swam: 'swim', sang: 'sing', threw: 'throw', grew: 'grow', flew: 'fly', forgot: 'forget', won: 'win',
  slept: 'sleep', taught: 'teach', caught: 'catch', fought: 'fight', wore: 'wear', chose: 'choose', broke: 'break',
  fell: 'fall', meant: 'mean', understood: 'understand', done: 'do', driven: 'drive', spoken: 'speak', taken: 'take',
  given: 'give', known: 'know', drunk: 'drink', swum: 'swim', begun: 'begin', chosen: 'choose', broken: 'break' };
Object.assign(IRREG, PAST_IRREG);
const PRON = { i: ['mi', 1], me: ['mi', 1], you: ['īs', 2], he: ['kapla', 3], him: ['kapla', 3], she: ['kapla', 3],
  her: ['kapla', 3], it: ['ti', 3], we: ['blu', 1], us: ['blu', 1], they: ['mə̄', 3], them: ['mə̄', 3] };
const POSS = new Set(['my', 'your', 'his', 'its', 'our', 'their']);
const BE = new Set(['am', 'is', 'are', 'was', 'were', 'be', 'been', 'being']), HAVE = new Set(['have', 'has', 'had']),
  DO = new Set(['do', 'does', 'did']), WILL = new Set(['will', 'shall']), NEG = new Set(['not', 'never']);
const AUX_ROOT = { be: 'ton', have: 'bof', do: 'fū' };
// joins clauses; and/or only when what follows has its own verb
const CONJ = new Set(['and', 'or', 'but', 'because', 'so', 'if', 'while', 'although', 'though', 'nor', 'than']);
const QWORD = new Set(['what', 'who', 'where', 'how', 'why', 'when']);
const PARTICLE = new Set(['up', 'down', 'out', 'off', 'back', 'away', 'over']);
const CVERB = new Set(['think', 'say', 'know', 'hope', 'believe', 'tell', 'wonder', 'realize', 'hear', 'see', 'feel', 'guess',
  'mean', 'wish', 'promise', 'understand', 'remember', 'forget', 'ask', 'suppose', 'expect', 'doubt', 'notice', 'learn', 'admit', 'agree']);
const SUBJ = new Set(['i', 'you', 'he', 'she', 'it', 'we', 'they']);
// token i starts an inner clause: "that", a question word, or a subject followed by a verb/auxiliary
function complementStart(toks, i, finite) {
  const t = toks[i], nx = toks[i + 1], nx2 = toks[i + 2];
  if (t.w === 'that' && nx) return true;
  if (t.tag === 'q' && nx) return true;
  const subj = SUBJ.has(t.w) || (t.tag === 'noun' && !t.cands.length && NAMES.has(t.w));
  return subj && (finite.includes(nx?.tag) || (nx?.tag === 'neg' && finite.includes(nx2?.tag)));
}
const PERS = ['', '', 'm', 'l'];

const role = e => /modal/.test(e.c) ? 'modal' : /\bverb\b/.test(e.c) ? 'verb' : /noun/.test(e.c) ? 'noun'
  : /adj/.test(e.c) ? 'adj' : /adverb/.test(e.c) ? 'adv' : /prep/.test(e.c) ? 'prep' : /pron/.test(e.c) ? 'pron'
  : /det/.test(e.c) ? 'det' : /conj/.test(e.c) ? 'conj' : /quest|interog/.test(e.c) ? 'q' : /num/.test(e.c) ? 'num' : /interj/.test(e.c) ? 'interj' : 'other';

function expand(text) {
  return text.toLowerCase().replace(/[’`]/g, "'")
    .replace(/\bwon't\b/g, 'will not').replace(/\bcan't\b/g, 'can not').replace(/\bcannot\b/g, 'can not')
    .replace(/n't\b/g, ' not').replace(/'m\b/g, ' am').replace(/'re\b/g, ' are').replace(/'ll\b/g, ' will')
    .replace(/'ve\b/g, ' have').replace(/'d\b/g, ' would')
    .replace(/\b(it|he|she|that|what|who|where|there|here)'s\b/g, '$1 is').replace(/'s\b/g, '');  // other 's = possessive, dropped
}

// names: lowercase words with no lexicon entry to keep as-is, capitalized ("luke" -> Luke, Lukeka as object)
let NAMES = new Set();   // ponytail: module state for the duration of one sentence() call, avoids threading it everywhere
function sentence(ix, text, names = new Set()) {
  NAMES = names;
  const out = [];
  for (const [, body, end] of expand(text).matchAll(/([^.!?;:]+)([.!?;:]*)/g)) {
    const s = sentenceBody(ix, body, end.includes('?'));
    if (s) out.push(s[0].toUpperCase() + s.slice(1) + end);
  }
  return out.join(' ');
}

function sentenceBody(ix, body, question) {
  // 1. words (multi-word glosses first) with lexicon candidates
  const raw = body.match(/[a-z]+(?:-[a-z]+)*|,/g) || [];
  const toks = [];
  for (let i = 0; i < raw.length;) {
    let n = Math.min(4, raw.length - i), hit = null;
    for (; n >= 2 && !hit; n--) {
      const p = raw.slice(i, i + n).join(' ');
      if (!p.includes(',') && ix.en.has(p)) hit = { w: p, n, cands: ix.en.get(p).map(e => ({ e, l: p })) };
    }
    if (!hit) {
      const w = raw[i], cands = [];
      for (const l of lemmas(w)) for (const e of ix.en.get(l) || []) if (!cands.some(c => c.e === e)) cands.push({ e, l });
      hit = { w, n: 1, cands };
    }
    hit.roles = new Set(hit.cands.map(c => role(c.e)));
    toks.push(hit);
    i += hit.n;
  }
  // 2. tag
  const nounish = t => t && (t.roles.has('noun') || t.roles.has('adj')) && !PRON[t.w];
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i], w = t.w, p = toks[i - 1]?.tag, nx = toks[i + 1], R = t.roles;
    t.tag = w === ',' ? ',' : ['the', 'a', 'an', 'there', 'please'].includes(w) ? 'drop' : POSS.has(w) || (w === 'her' && nounish(nx)) ? 'drop'
      : w === 'to' ? (nx && nx.roles.has('verb') && !nx.roles.has('noun') || nx && /^(be|have|do|go)$/.test(nx.w) ? 'to' : 'prep')
      : PRON[w] ? 'pron' : BE.has(w) ? 'be' : HAVE.has(w) ? 'have' : DO.has(w) ? 'do' : WILL.has(w) ? 'will'
      : NEG.has(w) ? 'neg' : QWORD.has(w) ? 'q' : CONJ.has(w) ? 'conj'
      : w === 'that' || w === 'this' || w === 'these' || w === 'those' ? (nounish(nx) ? 'det' : 'pron')
      : R.size === 1 && R.has('interj') ? 'interj' : R.has('modal') ? 'modal' : R.has('det') || R.has('num') ? 'det'
      : R.has('prep') && R.has('verb') && (['pron', 'neg', 'do', 'will', 'modal', 'to'].includes(p) || t.cands.some(c => c.l !== w && role(c.e) === 'verb')) ? 'verb'
      : R.has('prep') ? 'prep'
      : null;
    if (PARTICLE.has(w) && ['verb', 'pron'].includes(p) && toks.slice(0, i).some(x => x.tag === 'verb'))
      t.tag = R.has('adv') ? 'adv' : 'drop';   // "throw up", "go back": up/off/away are adverbs, out/back/down/over have no entry
    if (t.tag) continue;
    const afterAux = ['be', 'have', 'do', 'will', 'modal', 'neg', 'to'].includes(p) && R.has('verb');
    const subjSeen = toks.slice(0, i).some(x => x.tag === 'pron' || x.tag === 'noun');
    const verbSeen = toks.slice(0, i).some(x => x.tag === 'verb');
    if (afterAux || (p === 'pron' && R.has('verb'))) t.tag = 'verb';
    else if (['det', 'adj', 'prep', 'drop'].includes(p) && (R.has('noun') || R.has('adj')))
      t.tag = R.has('adj') && (!R.has('noun') || nounish(nx) && nx.roles.has('noun')) ? 'adj' : 'noun';
    else if (R.has('verb') && (isPast(t) || (subjSeen && !verbSeen) || i === 0)) t.tag = 'verb';
    else t.tag = ['noun', 'adj', 'adv', 'verb', 'pron', 'q'].find(r => R.has(r)) || (/ly$/.test(w) ? 'adv' : 'noun');
  }
  // 3. clauses: split at commas/conjunctions; a piece without a verb joins the previous clause, unless it
  // opens with a preposition/adverb (then it stays a fronted phrase: "After the food, ...")
  const hasVerb = ts => ts.some(t => ['verb', 'be', 'have', 'do'].includes(t.tag));
  // "have to V" = must
  for (let i = 0; i < toks.length - 1; i++) if (toks[i].tag === 'have' && toks[i + 1].tag === 'to' && toks[i + 2]?.tag === 'verb')
    toks.splice(i, 2, { w: toks[i].w === 'had' ? 'had' : 'must', tag: 'modal', cands: ix.en.get('must').map(e => ({ e, l: 'must' })), roles: new Set(['modal']) });
  const pieces = [[]];
  const finite = ['verb', 'be', 'have', 'do', 'will', 'modal'];
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t.tag === ',' || (t.tag === 'conj' && pieces.at(-1).length)) pieces.push(Object.assign([], { comma: t.tag === ',' }));
    // "I think (that) Tom is ...": an inner clause after a thinking/saying verb becomes its own clause after a colon
    else if (pieces.at(-1).some(x => x.tag === 'verb' && x.cands.some(c => CVERB.has(c.l))) && complementStart(toks, i, finite)) {
      pieces.push(Object.assign([], { colon: true }));
      if (t.w === 'that' && !finite.includes(toks[i + 1]?.tag)) continue;   // complementizer "that" is dropped
    }
    if (t.tag !== ',') pieces.at(-1).push(t);
  }
  const clauses = [];
  for (const pc of pieces.filter(p => p.some(t => t.tag !== 'drop'))) {
    const lead = pc[0].tag === 'conj' ? 1 : 0;
    const vocative = pc.every(t => !t.cands.length && NAMES.has(t.w));   // ", Luke" = addressing someone, not a list item
    if (!clauses.length || vocative || hasVerb(pc) || !hasVerb(clauses.at(-1).toks) || ['prep', 'adv'].includes(pc[lead]?.tag)) clauses.push({ toks: pc, comma: pc.comma, colon: pc.colon });
    else {   // comma list inside a clause: "bread, rice, and fish" -> bread and rice and fish
      if (pc.comma && pc[0].tag !== 'conj') clauses.at(-1).toks.push({ w: 'and', tag: 'conj', cands: ix.en.get('and').map(e => ({ e, l: 'and' })) });
      clauses.at(-1).toks.push(...pc);
    }
  }
  let person = 3;
  return clauses.map((c, ci) => {
    const r = clause(c.toks, !question && (ci === 0 || !/^(and|or)$/.test(c.toks[0].w)), person);
    person = r.person;
    return (ci && c.colon ? ': ' : ci && c.comma ? ', ' : ci ? ' ' : '') + r.text;
  }).join('');
}

// "need", "feed" end in -ed but aren't past: only past if a candidate came from stripping the -ed
const isPast = t => !!PAST_IRREG[t.w] || (/ed$/.test(t.w) && t.cands.some(c => c.l !== t.w));

function pick(t, want) {
  const ok = t.cands.filter(c => role(c.e) === want);
  const best = (ok.length ? ok : t.cands).sort((a, b) => (b.l === t.w) - (a.l === t.w))[0];
  if (best) return best.e.w;
  return NAMES.has(t.w) ? t.w.replace(/(^|-)([a-z])/g, (_, d, c) => d + c.toUpperCase()) : '?' + t.w;
}

function conj(root, tense, person) {
  return root + { past: 'i', present: 'a', future: 'e', imperative: 'pa' }[tense] + PERS[person];
}

// noun phrase units: det* (adj|noun|pron)+ joined by and/or, plus trailing "of NP"
function units(ts) {
  const out = [];
  for (let i = 0; i < ts.length;) {
    const t = ts[i];
    if (['det', 'adj', 'noun', 'pron'].includes(t.tag)) {
      const np = { type: 'np', parts: [[]] };
      while (i < ts.length) {
        const x = ts[i];
        if (['det', 'adj', 'noun', 'pron'].includes(x.tag)) np.parts.at(-1).push(x);
        else if (x.tag === 'conj' && /^(and|or)$/.test(x.w) && ['det', 'adj', 'noun', 'pron'].includes(ts[i + 1]?.tag))
          { np.parts.push([]); np.parts.at(-1).join = x; }
        else break;
        i++;
      }
      while (ts[i]?.w === 'of' && ts[i + 1]) {    // "amount of food" -> blufa glæm mu ʼax
        const [sub] = units(ts.slice(i + 1, i + 2 + ts.slice(i + 2).findIndex(x => !['det', 'adj', 'noun', 'pron'].includes(x.tag)) >>> 0));
        if (!sub || sub.type !== 'np') break;
        np.of = (np.of || []).concat([[sub, ts[i]]]);
        i += 1 + sub.parts.flat().length + sub.parts.length - 1;
      }
      out.push(np);
    } else if (t.tag === 'prep') {
      const rest = units(ts.slice(i + 1));
      if (rest[0]?.type === 'np') {
        out.push({ type: 'pp', prep: t, np: rest[0] });
        i += 1 + rest[0].len;
      } else { out.push({ type: 'word', t }); i++; }
    } else { out.push({ type: 'word', t }); i++; }
    const u = out.at(-1);
    if (u.type === 'np') u.len = u.parts.flat().length + u.parts.length - 1 + (u.of || []).reduce((s, [n]) => s + 1 + n.len, 0);
  }
  return out;
}

function renderNP(np, obj) {
  const part = ts => {
    const dets = ts.filter(t => t.tag === 'det'), heads = ts.filter(t => t.tag === 'noun' || t.tag === 'pron'),
      adjs = ts.filter(t => t.tag === 'adj');
    if (!heads.length && adjs.length) heads.push(adjs.pop());   // "the rich" / predicate adjective
    const h = heads.map((t, k) => {
      if (t.tag === 'pron') return obj && (t.w === 'me' || t.w === 'i') ? 'dʼæ' : PRON[t.w]?.[0] || pick(t, 'pron');
      const w = pick(t, 'noun');
      return obj && k === heads.length - 1 ? w + 'ka' : w;
    });
    return [...dets.map(t => pick(t, 'det')), ...h, ...adjs.map(t => pick(t, 'adj'))].join(' ');
  };
  let s = np.parts.map((p, k) => (k ? pick(p.join, 'conj') + ' ' : '') + part(p)).join(' ');
  for (const [sub, of] of np.of || []) s += ' ' + renderNP(sub, false) + ' ' + pick(of, 'prep');
  return s;
}

function renderUnit(u, obj) {
  if (u.type === 'np') return renderNP(u, obj);
  if (u.type === 'pp') return renderNP(u.np, false) + ' ' + pick(u.prep, 'prep');
  const t = u.t;
  if (t.tag === 'q') return pick(t, 'q');
  if (t.tag === 'neg') return 'nu';
  if (t.tag === 'verb') return pick(t, 'verb');
  return pick(t, t.tag === 'adv' ? 'adv' : t.tag === 'conj' ? 'conj' : t.tag);
}

function clause(ts, canImperative, prevPerson) {
  const out = [];
  if (ts[0]?.tag === 'conj') out.push(pick(ts.shift(), 'conj'));
  ts = [...ts];
  // "be going to V" = future
  const gi = ts.findIndex((t, i) => t.w === 'going' && ts[i - 1]?.tag === 'be' && ts[i + 1]?.tag === 'to');
  if (gi > 0) ts.splice(gi - 1, 3, { w: 'will', tag: 'will', cands: [] });
  // main verb = first verb not after "to"; auxiliaries before it set tense; no verb -> last aux is the verb
  let vi = ts.findIndex((t, i) => t.tag === 'verb' && ts[i - 1]?.tag !== 'to');
  const auxIdx = ts.map((t, i) => ['be', 'have', 'do'].includes(t.tag) ? i : -1).filter(i => i >= 0 && (vi < 0 || i < vi));
  if (vi < 0 && auxIdx.length) vi = auxIdx.pop();
  if (vi < 0) return { text: [...out, ...units(ts.filter(t => t.tag !== 'drop' && t.tag !== 'will')).map(u => renderUnit(u, false))].join(' '), person: prevPerson };
  const v = ts[vi], pre = ts.slice(0, vi), post = ts.slice(vi + 1);
  const auxWords = pre.filter(t => ['be', 'have', 'do', 'will', 'modal'].includes(t.tag));
  const isAux = ['be', 'have', 'do'].includes(v.tag), root = isAux ? AUX_ROOT[IRREG[v.w] || v.w] || pick(v, 'verb') : pick(v, 'verb');
  const modal = auxWords.find(t => t.tag === 'modal');
  const neg = ts.some(t => t.tag === 'neg');
  let tense = auxWords.some(t => t.tag === 'will') ? 'future'
    : [...auxWords, v].some(t => ['was', 'were', 'did', 'had'].includes(t.w) || (t === v && isPast(t) && !auxWords.some(a => a.tag === 'be')))
      || auxWords.some(t => HAVE.has(t.w)) ? 'past' : 'present';
  // subject = first NP before the verb
  const preUnits = units(pre.filter(t => !['be', 'have', 'do', 'will', 'modal', 'neg', 'drop'].includes(t.tag)));
  const si = preUnits.findIndex(u => u.type === 'np');
  const subj = si >= 0 ? preUnits.splice(si, 1)[0] : null;
  let person = prevPerson;
  if (subj) { const h = subj.parts[0].filter(t => t.tag === 'pron' || t.tag === 'noun').at(-1); person = h && PRON[h.w] && subj.parts.length === 1 ? PRON[h.w][1] : 3; }
  if (!subj && canImperative && !auxWords.length && v.w === (IRREG[v.w] || v.w) && !/(ed|ing)$/.test(v.w) && pre.every(t => t.tag === 'drop')) { tense = 'imperative'; person = 2; }
  // after the verb: infinitive phrase ("to V ...") goes bare before the main verb with its own objects
  const ti = post.findIndex(t => t.tag === 'to');
  const mainPost = ti >= 0 ? post.slice(0, ti) : post, infPost = ti >= 0 ? post.slice(ti + 1) : [];
  const copula = root === 'ton';
  const place = (ts2, before = []) => {   // objects first, then adverbs/PPs in English order
    const us = [...before, ...units(ts2.filter(t => !['drop', 'neg', 'to', 'will'].includes(t.tag)))];
    return [...us.filter(u => u.type === 'np').map(u => renderUnit(u, !copula)), ...us.filter(u => u.type !== 'np').map(u => renderUnit(u, false))];
  };
  let inf = [];
  if (infPost.length) {
    const iv = infPost.findIndex(t => t.tag === 'verb' || ['be', 'have', 'do'].includes(t.tag));
    const ivRoot = iv < 0 ? null : ['be', 'have', 'do'].includes(infPost[iv].tag) ? AUX_ROOT[IRREG[infPost[iv].w] || infPost[iv].w] : pick(infPost[iv], 'verb');
    inf = [...place(infPost.filter((_, k) => k !== iv)), ivRoot].filter(Boolean);
  }
  if (subj) out.push(renderNP(subj, false));
  out.push(...place(mainPost, preUnits), ...inf);
  if (modal) out.push(root, ...(neg ? ['nu'] : []), conj(pick(modal, 'modal'), tense, person));
  else out.push(...(neg ? ['nu'] : []), conj(root, tense, person));
  return { text: out.join(' '), person };
}

function tokenize(text) {
  return (text.match(/[\p{L}\p{M}ʼ'’`]+|[\p{P}\p{S}]+/gu) || []).map(tok =>
    /^[\p{P}\p{S}]+$/u.test(tok) ? { src: tok, punctuation: true } : tok);
}

if (typeof module !== 'undefined') module.exports = { index, toEnglish, toConlang, sentence, norm, fold };
