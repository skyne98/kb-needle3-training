
import sys, json, re, random, time, torch, torch.nn.functional as F
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# GRPO following TRL (same validated loop as rl_grpo.py / KB section 11):
# group-scaled advantages, un-detached coef_1 = exp(lp-old_lp), clip 0.2,
# k3 KL beta=0.001, mu=2, loss_type="grpo" (per-seq token-mean), temp=1.0 rollouts.
TEMP = 1.0; EPS = 0.2; BETA = 0.001; MU = 2; LR = float(sys.argv[1]) if len(sys.argv)>1 else 2e-4
G = 16; PROMPTS_PER_ITER = 8; ITERS = int(sys.argv[2]) if len(sys.argv)>2 else 60; T_FIXED = 320; MB = 32

torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
END_TOOL = tok.p2id["</tool_call>"]; IM_END = tok.p2id["<|im_end|>"]
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")

def decode(ids):
    return "".join(tok.pieces[t] for t in ids).replace("\u2581", " ")

TOOLS = [
 {"name":"move","description":"Move through the maze. path is a string of U/D/L/R moves.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
]

DIRS = {"U":(-1,0), "D":(1,0), "L":(0,-1), "R":(0,1)}
def bfs_dist(grid, goal):
    n = len(grid); dist = [[10**9]*n for _ in range(n)]
    dist[goal[0]][goal[1]] = 0; q = [goal]
    for r, c in q:
        for dr, dc in DIRS.values():
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "#" and dist[nr][nc] > dist[r][c]+1:
                dist[nr][nc] = dist[r][c]+1; q.append((nr, nc))
    return dist

def make_maze(n, rng):
    while True:
        grid = []
        for r in range(n):
            row = []
            for c in range(n):
                border = r in (0, n-1) or c in (0, n-1)
                row.append("#" if border or rng.random() < 0.22 else ".")
            grid.append(row)
        free = [(r, c) for r in range(n) for c in range(n) if grid[r][c] == "."]
        if len(free) < (6 if n<=5 else 10): continue
        s, gl = rng.sample(free, 2)
        dist = bfs_dist(grid, gl)
        d0 = dist[s[0]][s[1]]
        if (3 if n<=5 else 6) <= d0 <= (9 if n<=5 else 18):
            grid[s[0]][s[1]] = "S"; grid[gl[0]][gl[1]] = "G"
            text = "\n".join("".join(row) for row in grid)
            q = (f"Maze (S=start, G=goal, #=wall, .=free):\n{text}\n"
                 f"Find a path from S to G. Call the move tool with path set to a string of U, D, L, R moves.")
            return (q, {"grid": ["".join(row) for row in grid], "start": s, "goal": gl, "dist": dist, "d0": d0})

def make_mazes(count, seed, size=7):
    rng = random.Random(seed)
    return [make_maze(size, rng) for _ in range(count)]

def path_cells(maze):
    (r, c) = maze["start"]; (gr, gc) = maze["goal"]; dist = maze["dist"]; cells = [(r, c)]
    while (r, c) != (gr, gc):
        for ch, (dr, dc) in DIRS.items():
            nr, nc = r+dr, c+dc
            if 0 <= nr < len(maze["grid"]) and 0 <= nc < len(maze["grid"]) and dist[nr][nc] == dist[r][c]-1:
                r, c = nr, nc; cells.append((r, c)); break
    return cells

def gold_move(maze, pos):
    dist = maze["dist"]; r, c = pos
    for ch in "DRUL":
        dr, dc = DIRS[ch]; nr, nc = r+dr, c+dc
        if 0 <= nr < len(maze["grid"]) and 0 <= nc < len(maze["grid"]) and dist[nr][nc] == dist[r][c]-1:
            return ch
    return "U"

def render_pos(maze, pos):
    rows = [list(row) for row in maze["grid"]]
    rows[pos[0]][pos[1]] = "P"
    return "\n".join("".join(row) for row in rows)

def nextmove_query(maze, pos):
    return (f"Maze (P=you, G=goal, #=wall, .=free):\n{render_pos(maze, pos)}\n"
            f"Move one step from P toward G. Call the move tool with path set to a single move: U, D, L or R.")

def sample_pos(maze, rng):
    cells = path_cells(maze)
    if rng.random() < 0.7 or len(cells) < 3:
        return cells[rng.randrange(len(cells)-1)]
    base = cells[rng.randrange(len(cells)-1)]
    opts = []
    for dr, dc in DIRS.values():
        nr, nc = base[0]+dr, base[1]+dc
        if 0 <= nr < len(maze["grid"]) and 0 <= nc < len(maze["grid"]) and maze["grid"][nr][nc] != "#" and maze["dist"][nr][nc] != maze["goal"]:
            opts.append((nr, nc))
    return rng.choice(opts) if opts else base

def make_nextmove(count, seed, size=7):
    rng = random.Random(seed); out = []
    while len(out) < count:
        _, maze = make_maze(size, rng)
        pos = sample_pos(maze, rng)
        out.append((nextmove_query(maze, pos), (maze, pos)))
    return out

train_cases = make_nextmove(64, 101)
eval_cases  = make_nextmove(16, 202)
eval_mazes  = make_mazes(16, 777, size=7)
print(f"nextmove train {len(train_cases)} eval {len(eval_cases)}", flush=True)

def prompt_ids(q):
    return [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), q)) + SPREFIX

@torch.no_grad()
def generate(id_lists, greedy=False, max_new=64):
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

def extract_path(text):
    m = re.search(r'"path"\s*:\s*"([^"]*)"', text)
    if not m: return ""
    return "".join(ch for ch in m.group(1).upper() if ch in DIRS)

def reward_next(path_str, maze, pos):
    if not path_str: return 0.0
    ch = path_str[0]; dr, dc = DIRS[ch]; r, c = pos[0]+dr, pos[1]+dc
    n = len(maze["grid"])
    if not (0 <= r < n and 0 <= c < n) or maze["grid"][r][c] == "#": return 0.0
    d = maze["dist"][r][c]
    if d >= 10**8: return 0.05
    return 1.0 if d == maze["dist"][pos[0]][pos[1]]-1 else 0.1

def reward_of(comp_text, case):
    maze, pos = case
    return reward_next(extract_path(comp_text), maze, pos)

@torch.no_grad()
def greedy_eval(cases, tag):
    outs, _ = generate([prompt_ids(q) for q, _ in cases], greedy=True)
    ok = 0
    for (_, (maze, pos)), o in zip(cases, outs):
        p = extract_path(decode(o))
        if p and reward_next(p, maze, pos) == 1.0: ok += 1
    # full navigation rollout: batched greedy next-move from S (all mazes in parallel)
    reached = 0
    states = [(mz, mz["start"], False) for _, mz in eval_mazes]
    for _step in range(40):
        act = [i for i, (_, _, dn) in enumerate(states) if not dn]
        if not act: break
        outs_r, _ = generate([prompt_ids(nextmove_query(states[i][0], states[i][1])) for i in act], greedy=True)
        for j, i in enumerate(act):
            maze, pos, _ = states[i]
            p = extract_path(decode(outs_r[j]))
            if not p:
                states[i] = (maze, pos, True); continue
            dr, dc = DIRS[p[0]]; nr, nc = pos[0]+dr, pos[1]+dc
            if not (0 <= nr < len(maze["grid"]) and 0 <= nc < len(maze["grid"])) or maze["grid"][nr][nc] == "#":
                states[i] = (maze, pos, True); continue
            npos = (nr, nc)
            states[i] = (maze, npos, npos == maze["goal"])
    reached = sum(1 for mz, pos, _ in states if pos == mz["goal"])
    print(f"[eval {tag}] step-acc {ok}/{len(cases)} rollout-reached {reached}/{len(eval_mazes)}", flush=True)
    return ok

greedy_eval(eval_cases, "base")

params = []
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"):
        Lw[k].requires_grad_(True); params.append(Lw[k])
model.head.requires_grad_(True); params.append(model.head)
# ---- Stage A: SFT warmup (pure GRPO cold-start fails: base output is format-gibberish) ----
def optimal_path(maze):
    (r, c) = maze["start"]; (gr, gc) = maze["goal"]; dist = maze["dist"]; out = []
    while (r, c) != (gr, gc):
        for ch, (dr, dc) in DIRS.items():
            nr, nc = r+dr, c+dc
            if 0 <= nr < len(maze["grid"]) and 0 <= nc < len(maze["grid"]) and dist[nr][nc] == dist[r][c]-1:
                out.append(ch); r, c = nr, nc; break
    return "".join(out)

compiled = torch.compile(model.forward, dynamic=False)
sft_opt = torch.optim.AdamW(params, lr=2e-4)
for ep in range(25):
    sft_cases = make_nextmove(512, 10000+ep*131)  # fresh positions every epoch: anti-memorization
    sft_ids = torch.full((len(sft_cases), T_FIXED), tok.pad_id, dtype=torch.long)
    sft_lab = torch.full((len(sft_cases), T_FIXED), -100, dtype=torch.long)
    for i, (q, mz) in enumerate(sft_cases):
        pids = prompt_ids(q)
        ans = tok.encode(json.dumps([{"name":"move","arguments":{"path":gold_move(mz[0], mz[1])}}])) + [END_TOOL, IM_END]
        full = pids + ans
        L = min(len(full), T_FIXED)
        sft_ids[i, :L] = torch.tensor(full[:L])
        for pos in range(len(pids), L): sft_lab[i, pos] = full[pos]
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
        tot += float(loss)
    print(f"[sft] epoch {ep+1} loss {tot:.3f}", flush=True)
greedy_eval(eval_cases, "sft")
# ---- Stage B: GRPO from SFT policy (ref = SFT snapshot) ----
ref_vals = [p.detach().clone() for p in params]
def swap_in(vals):
    with torch.no_grad():
        for p, v in zip(params, vals): p.copy_(v)
opt = torch.optim.AdamW(params, lr=LR)
rng = random.Random(5)  # compiled forward already created for SFT (same fixed shapes)
NBLOCKS = len(train_cases)//PROMPTS_PER_ITER

for it in range(1, ITERS+1):
    t0 = time.time()
    batch_cases = make_nextmove(PROMPTS_PER_ITER, 500000+it*977)  # fresh positions per iteration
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
    print(f"iter {it:2d} reward {rewards.mean():.3f} reached {(rewards>0.99).float().mean():.2f} clip {stats.get('clipfrac',0):.3f} kl {stats.get('kl',0):.4f} {time.time()-t0:.1f}s", flush=True)
    if it % 5 == 0:
        greedy_eval(batch_cases, f"iter{it}-trainblk")
        greedy_eval(eval_cases, f"iter{it}")

greedy_eval(eval_cases, "final")
state = {"head": model.head.detach().cpu()}
for i, Lw in enumerate(model.layers):
    for k in ("w_qkv","w_gate","out_proj"): state[f"L{i}.{k}"] = Lw[k].detach().cpu()
torch.save(state, "/tmp/bottest/rl_maze4_trained.pt")
print("DONE saved /tmp/bottest/rl_maze4_trained.pt", flush=True)
