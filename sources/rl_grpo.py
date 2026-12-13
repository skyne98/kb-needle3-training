
import sys, json, re, random, time, torch, torch.nn.functional as F
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# GRPO hyperparameters follow TRL GRPOConfig defaults (trl/trainer/grpo_config.py):
# temperature=1.0, epsilon=0.2 (epsilon_high=None -> 0.2), scale_rewards="group",
# beta=0.001 (DeepSeek-R1 value cited in TRL docs; TRL code default 0.0).
# num_iterations (mu): TRL default 1; we use 2 so the clipped ratio genuinely engages.
# loss_type="grpo": per-sequence token-mean, then batch mean (DeepSeekMath objective).
TEMP = 1.0; EPS = 0.2; BETA = 0.001; MU = 2; LR = float(sys.argv[1]) if len(sys.argv)>1 else 5e-6
G = 16; PROMPTS_PER_ITER = 8; ITERS = int(sys.argv[2]) if len(sys.argv)>2 else 25; T_FIXED = 320; MB = 32

torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
END_TOOL = tok.p2id["</tool_call>"]; IM_END = tok.p2id["<|im_end|>"]
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")

def decode(ids):
    return "".join(tok.pieces[t] for t in ids).replace("\u2581", " ")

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
            d = rng.choice(items)
            cases.append((f"A {c1s} is carrying a {d[0]}. Give the player {qphrase(q,rng)} {plur if q>1 else sing}.",
                          [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 1:
            cases.append((f"Do not set the weather. Give the player {qphrase(q,rng)} {plur if q>1 else sing}.",
                          [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 2:
            cases.append((f"Hand over {qphrase(q,rng)} {plur if q>1 else sing} to the player.",
                          [{"name":"give_item","arguments":{"item":sing,"quantity":q}}]))
        elif t == 3:
            cases.append((f"Spawn {qphrase(q,rng)} {c1p if q>1 else c1s} by the {rng.choice(places)}.",
                          [{"name":"spawn_enemy","arguments":{"enemy_type":c1s,"count":q}}]))
        elif t == 4:
            w = rng.choice(["sunny","rain","snow"])
            cases.append((f"Give the player {qphrase(q,rng)} {plur if q>1 else sing} and make it {w}.",
                          [{"name":"give_item","arguments":{"item":sing,"quantity":q}},{"name":"set_weather","arguments":{"weather":w}}]))
        elif t == 5:
            x, y = rng.randint(2,99), rng.randint(2,99)
            cases.append((f"Move the player to column {x}, row {y}.",
                          [{"name":"teleport_player","arguments":{"x":x,"y":y}}]))
        elif t == 6:
            d = rng.choice(items)
            cases.append((f"The {c1s} fled with a {d[0]}. Spawn {q} {c2p if q>1 else c2s}.",
                          [{"name":"spawn_enemy","arguments":{"enemy_type":c2s,"count":q}}]))
        else:
            x, y = rng.randint(2,50), rng.randint(2,50)
            cases.append((f"Give the player {qphrase(q,rng)} {plur if q>1 else sing} and teleport the player to x={x}, y={y}.",
                          [{"name":"give_item","arguments":{"item":sing,"quantity":q}},{"name":"teleport_player","arguments":{"x":x,"y":y}}]))
    return cases

ITEMS_TR = [("health potion","health potions"),("mana potion","mana potions"),("arrow","arrows"),("torch","torches"),("wooden shield","wooden shields"),("iron key","iron keys"),("rope","ropes"),("bomb","bombs")]
ITEMS_EV = [("elixir","elixirs"),("dagger","daggers"),("bandage","bandages"),("lantern","lanterns"),("scroll","scrolls"),("pebble","pebbles")]
train_cases = make_cases(32, 11, ITEMS_TR, ["gate","crypt","forest","bridge"])
eval_cases  = make_cases(16, 77, ITEMS_EV, ["tower","cave","dock","ruins"])

def prompt_ids(q):
    return [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), q)) + SPREFIX

@torch.no_grad()
def generate(id_lists, greedy=False, max_new=48):
    # returns (completion_ids, old_logprobs) per row; temp=1.0 so old_lp is exact policy logprob
    B = len(id_lists); T = max(len(s) for s in id_lists)
    cache = model.new_cache(B, T + max_new + 16)
    inp = torch.full((B, T), tok.pad_id, dtype=torch.long)
    lens = torch.tensor([len(s) for s in id_lists])
    for i, s in enumerate(id_lists): inp[i, :len(s)] = torch.tensor(s)
    logits = model.step(cache, inp.cuda(), lens.cuda(), window=0)
    outs = [[] for _ in range(B)]; oldlps = [[] for _ in range(B)]; done = [False]*B
    for _ in range(max_new):
        lp = torch.log_softmax(logits.float(), -1)
        if greedy: nxt = logits.argmax(-1)
        else:
            p = torch.softmax(logits.float(), -1); nxt = torch.multinomial(p, 1).squeeze(1)
        chosen_lp = lp.gather(1, nxt[:, None]).squeeze(1)
        for i in range(B):
            if not done[i]:
                t = int(nxt[i]); outs[i].append(t); oldlps[i].append(float(chosen_lp[i]))
                if t in (END_TOOL, IM_END): done[i] = True
        if all(done): break
        logits = model.step(cache, nxt[:, None].cuda(), window=0)
    return outs, oldlps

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
                match = sum(1 for k in ea if ga.get(k) == ea[k])
                r += 0.3 * (match/max(1,len(ea))) / len(exp)
    return min(r, 0.9)

@torch.no_grad()
def greedy_eval(cases, tag):
    outs, _ = generate([prompt_ids(q) for q, _ in cases], greedy=True)
    ok = sum(1 for (_, exp), o in zip(cases, outs) if parse(decode(o)) == exp)
    print(f"[eval {tag}] greedy exact {ok}/{len(cases)}", flush=True)
    return ok

greedy_eval(eval_cases, "base")

params = []
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"):
        Lw[k].requires_grad_(True); params.append(Lw[k])
model.head.requires_grad_(True); params.append(model.head)
ref_vals = [p.detach().clone() for p in params]   # reference (SFT) policy snapshot for KL
def swap_in(vals):
    with torch.no_grad():
        for p, v in zip(params, vals): p.copy_(v)
opt = torch.optim.AdamW(params, lr=LR)
compiled = torch.compile(model.forward, dynamic=False)
rng = random.Random(5)

def completion_logps(fwd, ids, labmask_pos, comp_lens):
    # returns per-token logps (B,T-1) aligned to lab positions via gather on labels==token
    lg, _ = fwd(ids)
    lp = F.log_softmax(lg[:, :-1].float(), -1)
    return lp

for it in range(1, ITERS+1):
    t0 = time.time()
    blk = ((it-1)//10) % 4
    batch_cases = train_cases[blk*PROMPTS_PER_ITER:(blk+1)*PROMPTS_PER_ITER]
    id_lists = [prompt_ids(q) for q, _ in batch_cases]
    roll_ids = [p for p in id_lists for _ in range(G)]
    comps, oldlps = generate(roll_ids, greedy=False)
    rewards = torch.tensor([reward(parse(decode(comps[gi*G+j])), batch_cases[gi][1])
                            for gi in range(PROMPTS_PER_ITER) for j in range(G)]).reshape(PROMPTS_PER_ITER, G)
    # TRL scale_rewards="group": A = (r - mean_g) / (std_g + 1e-4), std over group (unbiased)
    mean_g = rewards.mean(1, keepdim=True); std_g = rewards.std(1, keepdim=True)
    advantages = ((rewards - mean_g)/(std_g + 1e-4)).reshape(-1)
    advantages = torch.nan_to_num(advantages, nan=0.0)
    # fixed-shape batch: prompt+prefix+completion, completion-only mask
    N = len(roll_ids)
    ids = torch.full((N, T_FIXED), tok.pad_id, dtype=torch.long)
    lab = torch.full((N, T_FIXED), -100, dtype=torch.long)
    old_lp_t = torch.zeros(N, T_FIXED-1)
    for i, comp in enumerate(comps):
        full = roll_ids[i] + comp
        L = min(len(full), T_FIXED)
        ids[i, :L] = torch.tensor(full[:L])
        start = len(roll_ids[i])
        for pos in range(start, min(len(full), T_FIXED)):
            lab[i, pos] = full[pos]
        for j, v in enumerate(oldlps[i]):
            if start + j - 1 < T_FIXED-1: old_lp_t[i, start+j-1] = v
    ids = ids.cuda(); lab = lab.cuda(); old_lp_t = old_lp_t.cuda()
    mask = (lab[:, 1:] != -100).float()
    # reference logprobs (eager forward under swapped-in ref weights)
    train_vals = [p.detach().clone() for p in params]
    swap_in(ref_vals)
    ref_lp = torch.zeros(N, T_FIXED-1)
    with torch.no_grad():
        for mb0 in range(0, N, MB):
            lg, _ = model.forward(ids[mb0:mb0+MB])
            lp = F.log_softmax(lg[:, :-1].float(), -1)
            ref_lp[mb0:mb0+MB] = lp.gather(2, lab[mb0:mb0+MB, 1:].clamp(min=0)[:, :, None]).squeeze(2).cpu()
    swap_in(train_vals)
    ref_lp = ref_lp.cuda()
    stats = {}
    for mu in range(MU):
        opt.zero_grad(set_to_none=True)
        n_micro = (N + MB - 1)//MB; clipped = 0; tot_tok = 0; kl_sum = 0.0
        for mb0 in range(0, N, MB):
            sl = slice(mb0, mb0+MB)
            lg, _ = compiled(ids[sl])
            lp_all = F.log_softmax(lg[:, :-1].float(), -1)
            per_token_logps = lp_all.gather(2, lab[sl, 1:].clamp(min=0)[:, :, None]).squeeze(2)
            m = mask[sl]; A = advantages[sl].cuda()[:, None]
            log_ratio = per_token_logps - old_lp_t[sl]
            coef_1 = torch.exp(log_ratio)
            coef_2 = torch.clamp(coef_1, 1-EPS, 1+EPS)
            per_token_loss1 = coef_1 * A
            per_token_loss2 = coef_2 * A
            per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
            # Schulman k3 KL estimator (TRL): exp(ref-lp) - (ref-lp) - 1
            kl = torch.exp(ref_lp[sl] - per_token_logps) - (ref_lp[sl] - per_token_logps) - 1
            per_token_loss = per_token_loss + BETA * kl
            # loss_type="grpo": per-sequence token-mean, then batch mean; / accum steps
            loss = ((per_token_loss * m).sum(1)/m.sum(1).clamp(min=1.0)).mean()/n_micro
            loss.backward()
            with torch.no_grad():
                clipped += int((((coef_1 < 1-EPS) | (coef_1 > 1+EPS)) & (m > 0)).sum()); tot_tok += int(m.sum()); kl_sum += float((kl*m).sum())
            stats = {"clipfrac": clipped/max(1,tot_tok), "kl": kl_sum/max(1,tot_tok)}
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    print(f"iter {it:2d} reward {rewards.mean():.3f} exact {(rewards>0.99).float().mean():.2f} clip {stats.get('clipfrac',0):.3f} kl {stats.get('kl',0):.4f} {time.time()-t0:.1f}s", flush=True)
    if it % 5 == 0:
        greedy_eval(batch_cases, f"iter{it}-trainblk")
        greedy_eval(eval_cases, f"iter{it}")

greedy_eval(eval_cases, "final")
state = {"head": model.head.detach().cpu()}
for i, Lw in enumerate(model.layers):
    for k in ("w_qkv","w_gate","out_proj"): state[f"L{i}.{k}"] = Lw[k].detach().cpu()
torch.save(state, "/tmp/bottest/rl_trained.pt")
print("DONE saved /tmp/bottest/rl_trained.pt", flush=True)
