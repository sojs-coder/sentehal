// Mini GPT inference in plain JS: same math as model/gpt.py, greedy decoding with a key/value cache.
// Load with MiniGPT.load('model/') in the browser, or MiniGPT.fromBuffers(json, arrayBuffer) in node.
const MiniGPT = (() => {
  const EN = '\x01', SEN = '\x02', END = '\n';

  function f16(h) {   // IEEE half -> float
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  // erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): PyTorch's nn.GELU is the exact erf form
  function erf(x) {
    const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function fromBuffers(meta, buf) {
    const u16 = new Uint16Array(buf), W = {};
    for (const t of meta.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1), out = new Float32Array(n), o = t.offset / 2;
      for (let i = 0; i < n; i++) out[i] = f16(u16[o + i]);
      W[t.name] = out;
    }
    const { n_layer: L, n_head: H, n_embd: C, block } = meta.cfg, hd = C / H, chars = meta.chars;
    const stoi = new Map(chars.map((c, i) => [c, i])), V = chars.length;

    // y = W x + b, W is [out, in] row-major (nn.Linear layout)
    const lin = (x, w, b, out) => {
      const n = x.length, m = w.length / n, y = new Float32Array(m);
      for (let r = 0; r < m; r++) { let s = b ? b[r] : 0; const o = r * n; for (let i = 0; i < n; i++) s += w[o + i] * x[i]; y[r] = s; }
      return y;
    };
    const ln = (x, w, b) => {
      let mu = 0, v = 0; for (const a of x) mu += a; mu /= x.length;
      for (const a of x) v += (a - mu) ** 2; v = 1 / Math.sqrt(v / x.length + 1e-5);
      return x.map((a, i) => (a - mu) * v * w[i] + b[i]);
    };

    // one token in, logits out; cache holds every earlier token's keys/values per layer
    function step(id, pos, cache) {
      let x = new Float32Array(C);
      for (let i = 0; i < C; i++) x[i] = W['tok.weight'][id * C + i] + W['pos.weight'][pos * C + i];
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`, qkv = lin(ln(x, W[p + 'ln1.weight'], W[p + 'ln1.bias']), W[p + 'qkv.weight'], W[p + 'qkv.bias']);
        const q = qkv.subarray(0, C);
        cache[l].k.push(qkv.slice(C, 2 * C)); cache[l].v.push(qkv.slice(2 * C));
        const att = new Float32Array(C), T = cache[l].k.length, sc = new Float32Array(T);
        for (let h = 0; h < H; h++) {
          const o = h * hd; let mx = -Infinity;
          for (let t = 0; t < T; t++) { let s = 0; const k = cache[l].k[t]; for (let d = 0; d < hd; d++) s += q[o + d] * k[o + d]; sc[t] = s / Math.sqrt(hd); mx = Math.max(mx, sc[t]); }
          let z = 0; for (let t = 0; t < T; t++) { sc[t] = Math.exp(sc[t] - mx); z += sc[t]; }
          for (let t = 0; t < T; t++) { const v = cache[l].v[t], a = sc[t] / z; for (let d = 0; d < hd; d++) att[o + d] += a * v[o + d]; }
        }
        const pr = lin(att, W[p + 'proj.weight'], W[p + 'proj.bias']);
        for (let i = 0; i < C; i++) x[i] += pr[i];
        const hdn = lin(ln(x, W[p + 'ln2.weight'], W[p + 'ln2.bias']), W[p + 'mlp.0.weight'], W[p + 'mlp.0.bias']).map(gelu);
        const mo = lin(hdn, W[p + 'mlp.2.weight'], W[p + 'mlp.2.bias']);
        for (let i = 0; i < C; i++) x[i] += mo[i];
      }
      return lin(ln(x, W['ln.weight'], W['ln.bias']), W['tok.weight']);   // tied output head
    }

    // ponytail: greedy only and stops at the context length (192 chars); sentences here average ~45
    function translate(text, to = 'sen') {
      const [a, b] = to === 'sen' ? [EN, SEN] : [SEN, EN];
      const ids = [...(a + text.normalize('NFC').trim() + b)].filter(c => stoi.has(c)).map(c => stoi.get(c));
      const cache = Array.from({ length: L }, () => ({ k: [], v: [] })), stop = new Set([END, EN, SEN].map(c => stoi.get(c)));
      let logits, out = '';
      ids.forEach((id, p) => { logits = step(id, p, cache); });
      for (let p = ids.length; p < block; p++) {
        let best = 0; for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
        if (stop.has(best)) break;
        out += chars[best];
        logits = step(best, p, cache);
      }
      return out;
    }
    // free-running continuation for chat: samples (temperature > 0) until a newline.
    // The prompt is cut from the left to fit the 192-char context; `keep` chars at the start (the system prompt) stay.
    function complete(prompt, { temperature = 0.8, keep = 0 } = {}) {
      let ids = [...prompt.normalize('NFC')].filter(c => stoi.has(c)).map(c => stoi.get(c));
      const room = block - 80;   // leave room for the reply
      if (ids.length > room) ids = keep < room ? [...ids.slice(0, keep), ...ids.slice(ids.length - (room - keep))] : ids.slice(-room);
      const cache = Array.from({ length: L }, () => ({ k: [], v: [] }));
      let logits, out = '';
      ids.forEach((id, p) => { logits = step(id, p, cache); });
      for (let p = ids.length; p < block; p++) {
        const mx = Math.max(...logits), pr = logits.map(l => Math.exp((l - mx) / temperature));
        let r = Math.random() * pr.reduce((a, b) => a + b), best = 0;
        while ((r -= pr[best]) > 0 && best < V - 1) best++;
        if (chars[best] === END) break;
        out += chars[best];
        logits = step(best, p, cache);
      }
      return out;
    }
    return { translate, complete, EN, SEN };
  }

  async function load(base = 'model/') {
    const [meta, buf] = await Promise.all([fetch(base + 'weights.json').then(r => r.json()), fetch(base + 'weights.bin').then(r => r.arrayBuffer())]);
    return fromBuffers(meta, buf);
  }
  return { load, fromBuffers };
})();

if (typeof module !== 'undefined') module.exports = MiniGPT;
