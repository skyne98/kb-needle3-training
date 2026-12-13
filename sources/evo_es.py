
import sys, json, re, random, time, torch
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# Evolution Strategies at Scale (Qiu et al., ICML 2026; arXiv:2509.24372), Algorithm 1:
#   eps_n ~ N(0,I);  R_n = R(theta + sigma*eps_n);  z-score normalize R;
#   theta += alpha * (1/N) * sum_n R_n * eps_n
# Their fixed hypers: N=30, sigma=0.001, alpha=5e-4 (no Adam/rank/mirroring/weight-decay).
# Deviations here (documented): N=40, alpha=0.002 (larger step: we afford ~30 generations,
# not their hundreds); perturbations restricted to the same proj+head subset GRPO trained.
N_POP = int(sys.argv[1]) if len(sys.argv)>1 else 40
SIGMA = float(sys.argv[2]) if len(sys.argv)>2 else 0.001
ALPHA = float(sys.argv[3]) if len(sys.argv)>3 else 0.002
GENS = int(sys.argv[4]) if len(sys.argv)>4 else 30
print(f"ES: N={N_POP} sigma={SIGMA} alpha={ALPHA} gens={GENS}", flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
END_TOOL = tok.p2id["</tool_call>"]; IM_END = tok.p2id["<|im_end|>"]
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")
def decode(ids): return "".join(tok.pieces[t] for t in ids).replace("\u2581", " ")

TOOLS = [
 {"name":"give_item","description":"Give an item to the player.","parameters":{"type":"object","properties":{"item":{"type":"string"},"quantity":{"type":"integer"}},"required":["item","quantity"]}},
 {"name":"set_weather","description":"Set the weather.","parameters":{"type":"object","properties":{"weather":{"type":"string","enum":["sunny","rain","snow"]}},"required":["weather"]}},
 {"name":"spawn_enemy","description":"Spawn enemies near the player.","parameters":{"type":"object","properties":{"enemy_type":{"type":"string","enum":["goblin","wolf","skeleton"]},"count":{"type":"integer"}},"required":["enemy_type","count"]}},
 {"name":"teleport_player","description":"Teleport the player to coordinates.","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}},
]
NUMW = {1:"a",2:"two",3:"three",4:"four",5:"five",6:"six"}
def qphrase(q, rng):
    if q == 1: return "a"
    return str(q) if rng.random() < 0.5 else NUMW[q]
def make_cases(n, seed, items, places):
    rng = random.Random(seed); cases = []
    cres = [("goblin","goblins"),("wolf","wolves"),("skeleton","skeletons")]
    while len(cases) < n:
        t = rng.randrange(8)
        sing, plur = rng.choice(items); q = rng.randint(1,6)
        c1s, c1p = rng.choice(cres); c2s, c2p = rng.choice(cres)
        if t == 0:
            d = rng.choice(items); cases.append((f"A {c1s} is carrying a {d[0]}. Give the player {qphrase(q,rng)} {plur if q>1 else sing}.", [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 1:
            cases.append((f"Do not set the weather. Give the player {qphrase(q,rng)} {plur if q>1 else sing}.", [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 2:
            cases.append((f"Hand over {qphrase(q,rng)} {plur if q>1 else sing} to the player.", [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 3:
            cases.append((f"Spawn {qphrase(q,rng)} {c1p if q>1 else c1s} by the {rng.choice(places)}.", [{"name":"spawn_enemy","arguments":{"enemy_type":c1s,"count":q}}]))
        elif t == 4:
            w = rng.choice(["sunny","rain","snow"]); cases.append((f"Give the player {qphrase(q,rng)} {plur if q>1 else sing} and make it {w}.", [{"name":"give_item","arguments":{"item":sing,"quantity":q}},{"name":"set_weather","arguments":{"weather":w}}]))
        elif t == 5:
            x, y = rng.randint(2,99), rng.randint(2,99); cases.append((f"Move the player to column {x}, row {y}.", [{"name":"teleport_player","arguments":{"x":x,"y":y}}]))
        elif t == 6:
            d = rng.choice(items); cases.append((f"The {c1s} fled with a {d[0]}. Spawn {q} {c2p if q>1 else c2s}.", [{"name":"spawn_enemy","arguments":{"enemy_type":c2s,"count":q}}]))
        else:
            x, y = rng.randint(2,50), rng.randint(2,50); cases.append((f"Give the player {qphrase(q,rng)} {plur if q>1 else sing} and teleport the player to x={x}, y={y}.", [{"name":"give_item","arguments":{"item":sing,"quantity":q}},{"name":"teleport_player","arguments":{"x":x,"y":y}}]))
    return cases
ITEMS_TR = [("health potion","health potions"),("mana potion","mana potions"),("arrow","arrows"),("torch","torches"),("wooden shield","wooden shields"),("iron key","iron keys"),("rope","ropes"),("bomb","bombs")]
ITEMS_EV = [("elixir","elixirs"),("dagger","daggers"),("bandage","bandages"),("lantern","lanterns"),("scroll","scrolls"),("pebble","pebbles")]
train_cases = make_cases(32, 11, ITEMS_TR, ["gate","crypt","forest","bridge"])
eval_cases  = make_cases(16, 77, ITEMS_EV, ["tower","cave","dock","ruins"])
fit_cases = train_cases[:32]
def prompt_ids(q): return [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), q)) + SPREFIX
FIT_IDS = [prompt_ids(q) for q, _ in fit_cases]
EVAL_IDS = [prompt_ids(q) for q, _ in eval_cases]

CUR_SEED = [4242]
@torch.no_grad()
def generate(id_lists, max_new=48, temp=0.0):
    B = len(id_lists); T = max(len(s) for s in id_lists)
    cache = model.new_cache(B, T + max_new + 16)
    inp = torch.full((B, T), tok.pad_id, dtype=torch.long)
    lens = torch.tensor([len(s) for s in id_lists])
    for i, s in enumerate(id_lists): inp[i, :len(s)] = torch.tensor(s)
    logits = model.step(cache, inp.cuda(), lens.cuda(), window=0)
    outs = [[] for _ in range(B)]; done = [False]*B
    sgen = torch.Generator(device="cuda"); sgen.manual_seed(CUR_SEED[0])
    for _ in range(max_new):
        if temp == 0.0:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits.float()/temp, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=sgen).squeeze(-1)
        for i in range(B):
            if not done[i]:
                t = int(nxt[i]); outs[i].append(t)
                if t in (END_TOOL, IM_END): done[i] = True
        if all(done): break
        logits = model.step(cache, nxt[:, None].cuda(), window=0)
    return outs

def parse(text):
    m = re.search(r"\[(.*?)\]", text, re.S)
    if not m: return None
    try: return json.loads("[" + m.group(1) + "]")
    except Exception: return None

def reward(got, exp):
    if got is None: return 0.0
    if got == exp: return 1.0
    r = 0.15
    for e in exp:
        for gc in got:
            if gc == e: r += 0.5/len(exp)
            elif isinstance(gc, dict) and gc.get("name") == e.get("name"):
                ea, ga = e.get("arguments", {}), gc.get("arguments", {})
                r += 0.3 * (sum(1 for k in ea if ga.get(k) == ea[k])/max(1,len(ea))) / len(exp)
    return min(r, 0.9)

# Smooth deterministic fitness batch: teacher-forced prompt+gold completion, completion-token logprob.
def _gold_ids(exp):
    return tok.encode("<think>\n\n</think>\n<tool_call>") + tok.encode(json.dumps(exp)) + [END_TOOL, IM_END]
_fit_seqs = []
for _q, _e in fit_cases:
    _p = [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), _q))
    _fit_seqs.append((_p, _gold_ids(_e)))
_TF_MAX = max(len(p)+len(a) for p, a in _fit_seqs)
FIT_BATCH = torch.full((len(_fit_seqs), _TF_MAX), tok.pad_id, dtype=torch.long)
FIT_LABEL = torch.full((len(_fit_seqs), _TF_MAX), -100, dtype=torch.long)
for _i, (_p, _a) in enumerate(_fit_seqs):
    _seq = _p + _a
    FIT_BATCH[_i, :len(_seq)] = torch.tensor(_seq)
    FIT_LABEL[_i, len(_p):len(_seq)] = torch.tensor(_a)
FIT_BATCH = FIT_BATCH.cuda(); FIT_LABEL = FIT_LABEL.cuda()
@torch.no_grad()
def fitness():
    # Smooth deterministic surrogate: mean completion-token logprob of the gold answer.
    # (Generation-reward fitness at this scale is sampling-noise-dominated; see log notes.
    #  This variant tests ES itself with a signal-bearing fitness, forward-only = cheap.)
    _out = model.forward(FIT_BATCH)
    logits = _out[0] if isinstance(_out, tuple) else _out
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    lab = FIT_LABEL[:, 1:]
    m = lab != -100
    tok_lp = lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return float((tok_lp*m).sum()/m.sum())

@torch.no_grad()
def greedy_eval(cases, ids_list, tag):
    outs = generate(ids_list)
    ok = sum(1 for (_, exp), o in zip(cases, outs) if parse(decode(o)) == exp)
    print(f"[eval {tag}] exact {ok}/{len(cases)}", flush=True)
    return ok

params = []
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"): params.append(Lw[k])
params.append(model.head)
npar = sum(p.numel() for p in params)
print(f"trainable params {npar/1e6:.1f}M tensors {len(params)}", flush=True)
t0 = time.time(); f0 = fitness(); print(f"base fitness {f0:.3f} ({time.time()-t0:.1f}s for one eval)", flush=True)
greedy_eval(eval_cases, EVAL_IDS, "base")

gen = torch.Generator(device="cuda"); gen.manual_seed(1234)
for gidx in range(1, GENS+1):
    CUR_SEED[0] = 1000 + gidx
    t0 = time.time()
    base_vals = [p.detach().clone() for p in params]
    # sample population perturbations (resident on GPU: VRAM is ample for this model size)
    half = [[torch.randn(p.shape, device="cuda", dtype=torch.float32, generator=gen) for p in params] for _ in range(N_POP//2)]
    pop_eps = []
    for e_list in half:
        pop_eps.append(e_list)
        pop_eps.append([-e for e in e_list])  # mirrored/antithetic pair (variance reduction)
    fits = []
    scales = [float(b.float().std()) + 1e-12 for b in base_vals]
    with torch.no_grad():
        for eps_list in pop_eps:
            for p, b, e, s in zip(params, base_vals, eps_list, scales):
                p.copy_(b.float() + SIGMA*s*e.to(torch.float32))
            fits.append(fitness())
    fits_t = torch.tensor(fits)
    norm_r = (fits_t - fits_t.mean())/(fits_t.std() + 1e-8)   # z-score (repo reward_shaping.py)
    # theta += alpha * (1/N) sum_n Rhat_n * eps_n
    with torch.no_grad():
        for pi, p in enumerate(params):
            acc = torch.zeros_like(base_vals[pi], dtype=torch.float32)
            for n in range(N_POP):
                acc += float(norm_r[n]) * pop_eps[n][pi].float()
            p.copy_(base_vals[pi].float() + (ALPHA/N_POP) * scales[pi] * acc)
    del pop_eps
    torch.cuda.empty_cache()
    upd = float((torch.cat([(params[i].float()-base_vals[i].float()).reshape(-1) for i in range(len(params))]).norm() /
                 torch.cat([b.float().reshape(-1) for b in base_vals]).norm()))
    print(f"gen {gidx:2d} popfit mean {fits_t.mean():.3f} std {fits_t.std():.3f} max {fits_t.max():.3f} relupdate {upd:.4f} {time.time()-t0:.0f}s", flush=True)
    if gidx % 2 == 0 or gidx == GENS:
        greedy_eval(eval_cases, EVAL_IDS, f"gen{gidx}")

greedy_eval(eval_cases, EVAL_IDS, "final")
state = {"head": model.head.detach().cpu()}
for i, Lw in enumerate(model.layers):
    for k in ("w_qkv","w_gate","out_proj"): state[f"L{i}.{k}"] = Lw[k].detach().cpu()
torch.save(state, "/tmp/bottest/es_trained.pt")
print("DONE saved /tmp/bottest/es_trained.pt", flush=True)
