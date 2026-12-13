
import sys, json, re, random, time, torch, torch.nn.functional as F
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# Maze navigation as a LOCAL policy: right-hand-rule wall following on perfect mazes.
# State in prompt: spaced-cell grid (1 token/cell) with P at agent, heading word.
# Decision depends only on heading + 4 neighbours -> learnable; closed-loop self-correcting;
# guaranteed to reach goal in a perfect (tree) maze. SFT warmup on RH-rule traces (fresh
# mazes each epoch), then TRL-GRPO (same validated loop as rl_grpo.py) with verifiable
# simulator reward: sampled move == RH-correct move -> 1.0, legal -> 0.2, illegal -> 0.
# True task metric reported separately: batched greedy rollout reached-goal rate.
EPS = 0.2; BETA = 0.001; MU = 2; LR = float(sys.argv[1]) if len(sys.argv)>1 else 1e-4
G = 16; PROMPTS_PER_ITER = 8; ITERS = int(sys.argv[2]) if len(sys.argv)>2 else 30
T_FIXED = 192; MB = 32; CELLS = int(sys.argv[3]) if len(sys.argv)>3 else 4

torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
END_TOOL = tok.p2id["</tool_call>"]; IM_END = tok.p2id["<|im_end|>"]
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")
RELWORDS = {0:"forward",1:"right",2:"back",3:"left"}  # by (move-heading) mod 4
def rel_of(maze, pos, heading):
    hi = ORDER.index(heading); mv = rh_move(maze["grid"], pos, heading)
    return RELWORDS[(ORDER.index(mv)-hi) % 4]

def decode(ids):
    return "".join(tok.pieces[t] for t in ids).replace("\u2581", " ")

TOOLS = [
 {"name":"move","description":"Move one step through the maze. path is the move: right, forward, left or back (relative to your facing).","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
]
DIRS = {"U":(-1,0), "D":(1,0), "L":(0,-1), "R":(0,1)}
ORDER = ["U","R","D","L"]  # clockwise
WORDS = {"U":"up (north)", "R":"right (east)", "D":"down (south)", "L":"left (west)"}

def bfs_dist(grid, goal):
    n = len(grid); dist = [[10**9]*n for _ in range(n)]
    dist[goal[0]][goal[1]] = 0; q = [goal]
    for r, c in q:
        for dr, dc in DIRS.values():
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "#" and dist[nr][nc] > dist[r][c]+1:
                dist[nr][nc] = dist[r][c]+1; q.append((nr, nc))
    return dist

def perfect_maze(C, rng):
    n = 2*C+1
    grid = [["#"]*n for _ in range(n)]
    visited = {(0,0)}; stack = [(0,0)]; grid[1][1] = "."
    while stack:
        r, c = stack[-1]; nbrs = []
        for dr, dc in DIRS.values():
            nr, nc = r+dr, c+dc
            if 0 <= nr < C and 0 <= nc < C and (nr,nc) not in visited: nbrs.append((nr,nc,dr,dc))
        if not nbrs: stack.pop(); continue
        nr, nc, dr, dc = rng.choice(nbrs)
        grid[2*nr+1][2*nc+1] = "."; grid[2*r+1+dr][2*c+1+dc] = "."
        visited.add((nr,nc)); stack.append((nr,nc))
    start = (1,1)
    dist0 = bfs_dist(grid, start)
    goal = max(((r,c) for r in range(C) for c in range(C)), key=lambda cell: dist0[2*cell[0]+1][2*cell[1]+1])
    goal = (2*goal[0]+1, 2*goal[1]+1)
    grid[start[0]][start[1]] = "S"; grid[goal[0]][goal[1]] = "G"
    return {"grid": grid, "start": start, "goal": goal, "dist": bfs_dist(grid, goal)}

def rh_move(grid, pos, heading):
    hi = ORDER.index(heading)
    for dch in (ORDER[(hi+1)%4], heading, ORDER[(hi+3)%4], ORDER[(hi+2)%4]):  # right, straight, left, back
        dr, dc = DIRS[dch]; nr, nc = pos[0]+dr, pos[1]+dc
        if 0 <= nr < len(grid) and 0 <= nc < len(grid) and grid[nr][nc] != "#":
            return dch
    return heading

def render(maze, pos):
    rows = []
    for r, row in enumerate(maze["grid"]):
        chars = ["P" if (r, c) == pos else ch for c, ch in enumerate(row)]
        rows.append(" ".join(chars))
    return "\n".join(rows)

def query(maze, pos, heading):
    hi = ORDER.index(heading)
    def cell_at(dch):
        dr, dc = DIRS[dch]; nr, nc = pos[0]+dr, pos[1]+dc
        gg = maze["grid"]
        ch = gg[nr][nc] if 0 <= nr < len(gg) and 0 <= nc < len(gg) else "#"
        return "." if ch != "#" else "#"
    right = cell_at(ORDER[(hi+1)%4]); ahead = cell_at(heading)
    left = cell_at(ORDER[(hi+3)%4]); behind = cell_at(ORDER[(hi+2)%4])
    return (f"You are in a maze. Right cell: {right}. Ahead cell: {ahead}. Left cell: {left}. Behind cell: {behind}. "
            f"(# = wall, . = free) Move one step: if your right cell is free move right, else if ahead is free move forward, "
            f"else if your left cell is free move left, else turn back. Call the move tool with path set to the move you choose: right, forward, left or back.")

def rh_cases_from_maze(maze, rng, take=12):
    pos = maze["start"]; heading = "R"; cases = []
    for _ in range(400):
        if pos == maze["goal"]: break
        cases.append((query(maze, pos, heading), (maze, pos, heading)))
        mv = rh_move(maze["grid"], pos, heading)
        dr, dc = DIRS[mv]; pos = (pos[0]+dr, pos[1]+dc); heading = mv
    rng.shuffle(cases)
    return cases[:take]

def make_rhcases(count, seed, C=CELLS):
    rng = random.Random(seed); out = []
    while len(out) < count:
        out += rh_cases_from_maze(perfect_maze(C, rng), rng)
    return out[:count]

def synthetic_cases(count, seed):
    rng = random.Random(seed); out = []
    combos = [(h, p) for h in ORDER for p in
              ["".join("." if b == "1" else "#" for b in format(bits, "04b"))
               for bits in range(1, 16)]]
    # bits over (right,ahead,left,behind); value 0 (####) excluded above via range(1,16)
    for _ in range(count):
        h, pat = rng.choice(combos)
        grid = [["#"]*3 for _ in range(3)]; grid[1][1] = "."; grid[0][0] = "G"
        hi = ORDER.index(h)
        for dch, ch in zip((ORDER[(hi+1)%4], h, ORDER[(hi+3)%4], ORDER[(hi+2)%4]), pat):
            dr, dc = DIRS[dch]; grid[1+dr][1+dc] = ch
        mz = {"grid": grid, "start": (1,1), "goal": (0,0), "dist": None}
        out.append((query(mz, (1,1), h), (mz, (1,1), h)))
    return out

eval_cases = make_rhcases(32, 202)
eval_mazes = [perfect_maze(CELLS, random.Random(777+i)) for i in range(16)]
print(f"rhcases eval {len(eval_cases)} prompt tokens {len(prompt_ids(eval_cases[0][0])) if False else 'n/a'}", flush=True)

def prompt_ids(q):
    return [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), q)) + SPREFIX
print(f"eval prompt tokens {len(prompt_ids(eval_cases[0][0]))}", flush=True)

@torch.no_grad()
def generate(id_lists, greedy=False, max_new=48):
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

RELIDX = {"forward":0, "right":1, "back":2, "left":3}
def extract_rel(text):
    m = re.search(r'"path"\s*:\s*"([^"]*)"', text)
    if not m: return ""
    w = m.group(1).strip().lower()
    return w if w in RELIDX else ""

def reward_of(comp_text, case):
    maze, pos, heading = case
    w = extract_rel(comp_text)
    if not w: return 0.0
    if w == rel_of(maze, pos, heading): return 1.0
    dch = ORDER[(ORDER.index(heading)+RELIDX[w]) % 4]
    dr, dc = DIRS[dch]; nr, nc = pos[0]+dr, pos[1]+dc
    n = len(maze["grid"])
    return 0.2 if (0 <= nr < n and 0 <= nc < n and maze["grid"][nr][nc] != "#") else 0.0

@torch.no_grad()
def greedy_eval(cases, tag, rollout=False):
    outs, _ = generate([prompt_ids(q) for q, _ in cases], greedy=True)
    ok = sum(1 for (_, case), o in zip(cases, outs) if reward_of(decode(o), case) == 1.0)
    msg = f"[eval {tag}] step-acc {ok}/{len(cases)}"
    if rollout:
        states = [(mz, mz["start"], "R", False) for mz in eval_mazes]
        steps_used = [0]*len(states)
        for _round in range(160):
            act = [i for i, s in enumerate(states) if not s[3]]
            if not act: break
            outs_r, _ = generate([prompt_ids(query(states[i][0], states[i][1], states[i][2])) for i in act], greedy=True)
            for j, i in enumerate(act):
                mz, pos, hd, _ = states[i]; steps_used[i] += 1
                w = extract_rel(decode(outs_r[j]))
                if not w: states[i] = (mz, pos, hd, True); continue
                p = ORDER[(ORDER.index(hd)+RELIDX[w]) % 4]  # env converts relative -> absolute
                dr, dc = DIRS[p]; nr, nc = pos[0]+dr, pos[1]+dc
                if not (0 <= nr < len(mz["grid"]) and 0 <= nc < len(mz["grid"])) or mz["grid"][nr][nc] == "#":
                    states[i] = (mz, pos, hd, False); continue  # wall bump: stay, retried next round
                npos = (nr, nc)
                states[i] = (mz, npos, p, npos == mz["goal"])
        reached = sum(1 for mz, pos, _, _ in states if pos == mz["goal"])
        msg += f" rollout-reached {reached}/{len(states)} avgsteps {sum(steps_used)/len(states):.0f}"
    print(msg, flush=True)
    return ok

greedy_eval(eval_cases, "base", rollout=False)

params = []
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"):
        Lw[k].requires_grad_(True); params.append(Lw[k])
model.head.requires_grad_(True); params.append(model.head)

# ---- Stage A: SFT on RH-rule traces, fresh mazes every epoch ----
compiled = torch.compile(model.forward, dynamic=False)
sft_opt = torch.optim.AdamW(params, lr=5e-4)
for ep in range(40):
    sft_cases = make_rhcases(512, 20000+ep*131) + synthetic_cases(512, 30000+ep*131)
    random.Random(ep).shuffle(sft_cases)
    sft_ids = torch.full((len(sft_cases), T_FIXED), tok.pad_id, dtype=torch.long)
    sft_lab = torch.full((len(sft_cases), T_FIXED), -100, dtype=torch.long)
    for i, (q, case) in enumerate(sft_cases):
        mz, pos, hd = case
        pids = prompt_ids(q)
        ans = tok.encode(json.dumps([{"name":"move","arguments":{"path":rel_of(mz, pos, hd)}}])) + [END_TOOL, IM_END]
        full = pids + ans
        L = min(len(full), T_FIXED)
        sft_ids[i, :L] = torch.tensor(full[:L])
        for p in range(len(pids), L): sft_lab[i, p] = full[p]
    sft_ids = sft_ids.cuda(); sft_lab = sft_lab.cuda()
    tot = 0.0
    for mb0 in range(0, len(sft_cases), MB):
        sl = slice(mb0, mb0+MB)
        lg, _ = compiled(sft_ids[sl])
        lp = F.log_softmax(lg[:, :-1].float(), -1)
        lab = sft_lab[sl, 1:]; m = lab != -100
        tok_lp = lp.gather(2, lab.clamp(min=0)[:, :, None]).squeeze(2)
        loss = -(tok_lp*m).sum()/m.sum()
        sft_opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); sft_opt.step()
        tot += float(loss.detach())
    print(f"[sft] epoch {ep+1} loss {tot:.3f}", flush=True)
greedy_eval(eval_cases, "sft", rollout=True)
_sft_state = {"head": model.head.detach().cpu()}
for _i, _Lw in enumerate(model.layers):
    for _k in ("w_qkv","w_gate","out_proj"): _sft_state[f"L{_i}.{_k}"] = _Lw[_k].detach().cpu()
torch.save(_sft_state, "/tmp/bottest/rl_maze10_sft.pt")
print("saved SFT checkpoint", flush=True)

# ---- Stage B: GRPO (TRL math, validated loop) ----
ref_vals = [p.detach().clone() for p in params]
def swap_in(vals):
    with torch.no_grad():
        for p, v in zip(params, vals): p.copy_(v)
opt = torch.optim.AdamW(params, lr=LR)
for it in range(1, ITERS+1):
    t0 = time.time()
    batch_cases = synthetic_cases(PROMPTS_PER_ITER//2, 600000+it*17) + make_rhcases(PROMPTS_PER_ITER//2, 500000+it*977)
    id_lists = [prompt_ids(q) for q, _ in batch_cases]
    roll_ids = [p for p in id_lists for _ in range(G)]
    comps, oldlps = generate(roll_ids, greedy=False)
    rewards = torch.tensor([reward_of(decode(comps[gi*G+j]), batch_cases[gi][1])
                            for gi in range(PROMPTS_PER_ITER) for j in range(G)]).reshape(PROMPTS_PER_ITER, G)
    mean_g = rewards.mean(1, keepdim=True); std_g = rewards.std(1, keepdim=True)
    advantages = ((rewards - mean_g)/(std_g + 1e-4)).reshape(-1)
    advantages = torch.nan_to_num(advantages, nan=0.0)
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
            kl = torch.exp(ref_lp[sl] - per_token_logps) - (ref_lp[sl] - per_token_logps) - 1
            per_token_loss = per_token_loss + BETA * kl
            loss = ((per_token_loss * m).sum(1)/m.sum(1).clamp(min=1.0)).mean()/n_micro
            loss.backward()
            with torch.no_grad():
                clipped += int((((coef_1 < 1-EPS) | (coef_1 > 1+EPS)) & (m > 0)).sum()); tot_tok += int(m.sum()); kl_sum += float((kl*m).sum())
            stats = {"clipfrac": clipped/max(1,tot_tok), "kl": kl_sum/max(1,tot_tok)}
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    print(f"iter {it:2d} reward {rewards.mean():.3f} correct {(rewards>0.99).float().mean():.2f} clip {stats.get('clipfrac',0):.3f} kl {stats.get('kl',0):.4f} {time.time()-t0:.1f}s", flush=True)
    if it % 5 == 0:
        greedy_eval(eval_cases, f"iter{it}")

greedy_eval(eval_cases, "final", rollout=True)
eval_mazes = [perfect_maze(6, random.Random(4242+i)) for i in range(16)]
greedy_eval(eval_cases, "final-C6-generalize", rollout=True)
state = {"head": model.head.detach().cpu()}
for i, Lw in enumerate(model.layers):
    for k in ("w_qkv","w_gate","out_proj"): state[f"L{i}.{k}"] = Lw[k].detach().cpu()
torch.save(state, "/tmp/bottest/rl_maze10_trained.pt")
print("DONE saved /tmp/bottest/rl_maze10_trained.pt", flush=True)
