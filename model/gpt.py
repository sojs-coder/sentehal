"""Mini GPT for Sentəhal: a character-level, decoder-only transformer (nanoGPT-style) that predicts the next character.

Every training line is a pair in one direction or the other:
    ⟨en⟩I ate the bread.⟨sen⟩Mi ʼofāmka məi.\n
    ⟨sen⟩Mi ʼofāmka məi.⟨en⟩I ate the bread.\n
so translation is just continuing a prompt, and `generate` can free-run from any prompt.

    .venv/Scripts/python model/gpt.py train [--resume]
    .venv/Scripts/python model/gpt.py translate "I ate the bread."        (English -> Sentəhal)
    .venv/Scripts/python model/gpt.py translate "Mi ʼofāmka məi." --to en
    .venv/Scripts/python model/gpt.py generate "⟨en⟩The horse"
    .venv/Scripts/python model/gpt.py eval
"""
import math, os, random, sqlite3, sys, time, unicodedata
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, '..', 'corpus.db')
CKPT = os.path.join(HERE, 'ckpt.pt')
EN, SEN, END = '\x01', '\x02', '\n'          # shown as ⟨en⟩ ⟨sen⟩ in prompts
CFG = dict(n_layer=6, n_head=6, n_embd=384, block=512, dropout=0.1)
TRAIN = dict(batch=128, iters=12000, lr=1e-3, min_lr=1e-4, warmup=300, eval_every=1000)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
sys.stdout.reconfigure(encoding='utf-8')


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(c['n_embd']), nn.LayerNorm(c['n_embd'])
        s.qkv, s.proj = nn.Linear(c['n_embd'], 3 * c['n_embd']), nn.Linear(c['n_embd'], c['n_embd'])
        s.mlp = nn.Sequential(nn.Linear(c['n_embd'], 4 * c['n_embd']), nn.GELU(), nn.Linear(4 * c['n_embd'], c['n_embd']), nn.Dropout(c['dropout']))
        s.h, s.drop = c['n_head'], c['dropout']

    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.drop if s.training else 0)
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + s.mlp(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, vocab, c):
        super().__init__()
        s.c = c
        s.tok, s.pos = nn.Embedding(vocab, c['n_embd']), nn.Embedding(c['block'], c['n_embd'])
        s.blocks = nn.Sequential(*[Block(c) for _ in range(c['n_layer'])])
        s.ln, s.head = nn.LayerNorm(c['n_embd']), nn.Linear(c['n_embd'], vocab, bias=False)
        s.head.weight = s.tok.weight              # tied input/output embeddings, as in GPT-2
        for mod in s.modules():                   # GPT-2 init: small weights, or the first logits are huge
            if isinstance(mod, (nn.Linear, nn.Embedding)): nn.init.normal_(mod.weight, std=0.02)
            if isinstance(mod, nn.Linear) and mod.bias is not None: nn.init.zeros_(mod.bias)

    def forward(s, idx, targets=None):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        logits = s.head(s.ln(s.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(s, idx, max_new=200, stop=(), temperature=0.0):
        for _ in range(max_new):
            logits, _ = s(idx[:, -s.c['block']:])
            logits = logits[:, -1]
            nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else \
                torch.multinomial(F.softmax(logits / temperature, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if nxt.item() in stop: break
        return idx


# ---------------- data ----------------
def pairs():
    rows = sqlite3.connect(DB).execute('SELECT en, sentehal FROM pairs').fetchall()
    return [(unicodedata.normalize('NFC', e), unicodedata.normalize('NFC', s)) for e, s in rows]

def split(ps):
    # ponytail: fixed-seed 1% holdout; same split every run as long as the corpus doesn't change
    random.Random(0).shuffle(ps)
    n = max(1, len(ps) // 100)
    return ps[n:], ps[:n]

def lines(ps):
    out = [EN + e + SEN + s + END for e, s in ps] + [SEN + s + EN + e + END for e, s in ps]
    random.shuffle(out)
    return ''.join(out)

def load(path=CKPT):
    ck = torch.load(path, map_location=dev)
    m = GPT(len(ck['chars']), ck['cfg']).to(dev)
    m.load_state_dict(ck['model']); m.eval()
    return m, ck['chars']

def translate(m, chars, text, to='sen'):
    stoi = {c: i for i, c in enumerate(chars)}
    a, b = (EN, SEN) if to == 'sen' else (SEN, EN)
    p = a + unicodedata.normalize('NFC', text.strip()) + b
    idx = torch.tensor([[stoi[c] for c in p if c in stoi]], device=dev)
    out = m.generate(idx, stop={stoi[END], stoi[EN], stoi[SEN]})
    return ''.join(chars[i] for i in out[0, idx.shape[1]:].tolist()).rstrip(END + EN + SEN)


# ---------------- commands ----------------
def train(resume=False):
    torch.manual_seed(0); random.seed(0)
    tr, va = split(pairs())
    text_tr, text_va = lines(tr), lines(va)
    chars = sorted(set(text_tr + text_va))
    stoi = {c: i for i, c in enumerate(chars)}
    assert len(chars) < 256
    table = {ord(c): i for i, c in enumerate(chars)}   # one byte per character: ~100 MB instead of GBs of Python ints
    enc = lambda t: torch.frombuffer(bytearray(t.translate(table).encode('latin-1')), dtype=torch.uint8)
    dtr, dva = enc(text_tr), enc(text_va)
    del text_tr, text_va
    print(f'{len(tr)} train / {len(va)} val pairs, {len(dtr) / 1e6:.1f}M train chars, vocab {len(chars)}')

    m = GPT(len(chars), CFG).to(dev)
    print(f'{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters')
    opt = torch.optim.AdamW(m.parameters(), lr=TRAIN['lr'], betas=(0.9, 0.95), weight_decay=0.1)
    B, T = TRAIN['batch'], CFG['block']
    start = 0
    if resume:
        ck = torch.load(CKPT, map_location=dev)
        assert ck['chars'] == chars, 'corpus changed since the checkpoint; train from scratch'
        m.load_state_dict(ck['model'])
        if 'opt' in ck: opt.load_state_dict(ck['opt'])
        start = ck.get('iter', 4000)   # ponytail: first checkpoint predates the 'iter' field; it was saved at 4000
        print(f'resuming from iter {start}')

    def batch(d):
        ix = torch.randint(len(d) - T - 1, (B,))
        x = torch.stack([d[i:i + T] for i in ix]).long()
        y = torch.stack([d[i + 1:i + T + 1] for i in ix]).long()
        return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

    @torch.no_grad()
    def val_loss():
        m.eval()
        with torch.autocast(dev, torch.bfloat16):
            l = sum(m(*batch(dva))[1].item() for _ in range(50)) / 50
        m.train()
        return l

    best, t0 = 9e9, time.time()
    for it in range(start, TRAIN['iters'] + 1):
        w, n = TRAIN['warmup'], TRAIN['iters']
        lr = TRAIN['lr'] * it / w if it < w else TRAIN['min_lr'] + 0.5 * (TRAIN['lr'] - TRAIN['min_lr']) * (1 + math.cos(math.pi * (it - w) / (n - w)))
        for g in opt.param_groups: g['lr'] = lr
        if it % TRAIN['eval_every'] == 0:
            vl = val_loss()
            print(f'iter {it}: val loss {vl:.3f}  ({time.time() - t0:.0f}s)')
            if vl < best:
                best = vl
                torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'iter': it, 'chars': chars, 'cfg': CFG}, CKPT)
            m.eval()
            for e, s in va[:2]:
                print(f'   {e}  ->  {translate(m, chars, e)}   (want {s})')
            m.train()
        x, y = batch(dtr)
        with torch.autocast(dev, torch.bfloat16):
            _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    print(f'best val loss {best:.3f}, saved {CKPT}')


SYS = 'The following is a transcript of the Star Wars films.\n'
FILMS = ('starwarsiv.txt', 'starwarsv.txt', 'starwarsvi.txt')

def finetune(iters=1500, lr=1e-4):
    """Transcript model: continue Star Wars dialogue. Each example is SYS + consecutive script lines, one
    ⟨sen⟩Sentəhal⟨en⟩English line per spoken line (the chat renders turns the same way). Half of every batch
    is ordinary translation pairs so translation doesn't regress."""
    torch.manual_seed(0); random.seed(0)
    m, chars = load()
    stoi = {c: i for i, c in enumerate(chars)}
    T = m.c['block']
    db = sqlite3.connect(DB)
    nfc = lambda t: unicodedata.normalize('NFC', t)
    films = [[SEN + nfc(s) + EN + nfc(e) + END for e, s in
              db.execute('SELECT en, sentehal FROM pairs WHERE source=? ORDER BY id', (f,))] for f in FILMS]
    # ponytail: last 10% of each film held out for val loss
    tr = [f[:int(len(f) * 0.9)] for f in films]
    va = [f[int(len(f) * 0.9):] for f in films]
    enc = lambda t: [stoi[c] for c in t if c in stoi]

    def window(fs):
        f = random.choice(fs)
        i = random.randrange(len(f))
        ids = enc(SYS + ''.join(f[i:i + 20]))   # 512 chars hold ~7 lines
        return (ids + [stoi[END]] * (T + 1))[:T + 1]   # pad short tails with end-of-line

    trans_tr, _ = split(pairs())
    trans = enc(lines(random.sample(trans_tr, 40000)))   # ~2M chars of translation lines, for rehearsal

    def batch(fs, B=64, mix=True):
        rows = [window(fs) for _ in range(B // 2 if mix else B)]
        while len(rows) < B:
            j = random.randrange(len(trans) - T - 1); rows.append(trans[j:j + T + 1])
        d = torch.tensor(rows, device=dev)
        return d[:, :-1].contiguous(), d[:, 1:].contiguous()

    @torch.no_grad()
    def val_loss():
        m.eval()
        with torch.autocast(dev, torch.bfloat16):
            l = sum(m(*batch(va, mix=False))[1].item() for _ in range(20)) / 20
        m.train()
        return l

    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    best = 9e9
    m.train()
    for it in range(iters + 1):
        if it % 100 == 0:
            vl = val_loss()
            print(f'iter {it}: transcript val loss {vl:.3f}', flush=True)
            if vl < best:
                best = vl
                torch.save({'model': m.state_dict(), 'iter': it, 'chars': chars, 'cfg': m.c}, CKPT_SW)
        x, y = batch(tr)
        with torch.autocast(dev, torch.bfloat16):
            _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    print(f'best transcript val loss {best:.3f}, saved {CKPT_SW}')

CKPT_SW = os.path.join(HERE, 'ckpt-sw.pt')


def export(path=CKPT):
    """weights.bin (float16, tensors back to back) + weights.json (layout, characters, config) for model.js"""
    import json
    ck = torch.load(path, map_location='cpu')
    layout, off = [], 0
    with open(os.path.join(HERE, 'weights.bin'), 'wb') as f:
        for name, t in ck['model'].items():
            if name == 'head.weight': continue        # tied to tok.weight
            f.write(bytes(t.to(torch.float16).contiguous().view(torch.uint8).flatten().tolist()))
            layout.append({'name': name, 'shape': list(t.shape), 'offset': off})
            off += t.numel() * 2
    json.dump({'cfg': ck['cfg'], 'chars': ck['chars'], 'tensors': layout, 'iter': ck.get('iter')},
              open(os.path.join(HERE, 'weights.json'), 'w', encoding='utf8'), ensure_ascii=False)
    print(f'{off / 1e6:.1f} MB -> model/weights.bin')


def evaluate(n=500, path=CKPT):
    m, chars = load(path)
    _, va = split(pairs())
    va = va[:n]
    for to in ('sen', 'en'):
        hit = sum(translate(m, chars, e if to == 'sen' else s, to) == (s if to == 'sen' else e) for e, s in va)
        print(f'{"English -> Sentəhal" if to == "sen" else "Sentəhal -> English"}: {hit}/{len(va)} exact ({100 * hit / len(va):.1f}%)')


if __name__ == '__main__':
    cmd, *args = sys.argv[1:] or ['help']
    if cmd == 'train': train(resume='--resume' in args)
    elif cmd == 'eval': evaluate(path=CKPT_SW if '--sw' in args else CKPT)
    elif cmd == 'finetune': finetune()
    elif cmd == 'export': export(CKPT_SW if '--sw' in args else CKPT)
    elif cmd == 'translate':
        m, chars = load()
        print(translate(m, chars, args[0], 'en' if '--to' in args and args[args.index('--to') + 1] == 'en' else 'sen'))
    elif cmd == 'generate':
        m, chars = load()
        stoi = {c: i for i, c in enumerate(chars)}
        p = args[0].replace('⟨en⟩', EN).replace('⟨sen⟩', SEN)
        out = m.generate(torch.tensor([[stoi[c] for c in p if c in stoi]], device=dev), max_new=300, temperature=0.8)
        print(''.join(chars[i] for i in out[0].tolist()).replace(EN, '⟨en⟩').replace(SEN, '⟨sen⟩'))
    else: print(__doc__)
