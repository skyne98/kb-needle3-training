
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
        if len(free) < 10: continue
        s, gl = rng.sample(free, 2)
        dist = bfs_dist(grid, gl)
        d0 = dist[s[0]][s[1]]
        if 6 <= d0 <= 18:
            grid[s[0]][s[1]] = "S"; grid[gl[0]][gl[1]] = "G"
            text = "\n".join("".join(row) for row in grid)
            q = (f"Maze (S=start, G=goal, #=wall, .=free):\n{text}\n"
                 f"Find a path from S to G. Call the move tool with path set to a string of U, D, L, R moves.")
            return (q, {"grid": ["".join(row) for row in grid], "start": s, "goal": gl, "dist": dist, "d0": d0})

def make_mazes(count, seed, size=7):
    rng = random.Random(seed)
    return [make_maze(size, rng) for _ in range(count)]

train_cases = make_mazes(64, 101)
eval_cases  = make_mazes(16, 202)
print(f"train mazes {len(train_cases)} eval {len(eval_cases)} opt-len train "
      f"{min(m['d0'] for _,m in train_cases)}..{max(m['d0'] for _,m in train_cases)}", flush=True)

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

def simulate(path_str, maze):
    """Returns (reached, optimal, progress_reward). Stops at first illegal step."""
    grid, (r, c), dist, d0 = maze["grid"], maze["start"], maze["dist"], maze["d0"]
    n = len(grid)
    for ch in path_str:
        dr, dc = DIRS[ch]; nr, nc = r+dr, c+dc
        if not (0 <= nr < n and 0 <= nc < n) or grid[nr][nc] == "#": break
        r, c = nr, nc
        if (r, c) == maze["goal"]: break
    reached = (r, c) == maze["goal"]
    dend = dist[r][c]
    prog = 1.0 if dend >= 10**8 else max(-0.2, min(1.0, (d0-dend)/d0))
    rew = 0.7*prog + (0.3 if reached else 0.0)
    optimal = reached and len(path_str) == d0
    return reached, optimal, rew

def reward_of(comp_text, maze):
    p = extract_path(comp_text)
    if not p: return 0.0
    return simulate(p, maze)[2]

@torch.no_grad()
def greedy_eval(cases, tag):
    outs, _ = generate([prompt_ids(q) for q, _ in cases], greedy=True)
    reached = opt = 0
    for (_, maze), o in zip(cases, outs):
        rr, oo, _ = simulate(extract_path(decode(o)), maze)
        reached += rr; opt += oo
    print(f"[eval {tag}] reached {reached}/{len(cases)} optimal {opt}/{len(cases)}", flush=True)
    return reached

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

sft_cases = make_mazes(384, 303)
sft_ids = torch.full((len(sft_cases), T_FIXED), tok.pad_id, dtype=torch.long)
sft_lab = torch.full((len(sft_cases), T_FIXED), -100, dtype=torch.long)
for i, (q, mz) in enumerate(sft_cases):
    pids = prompt_ids(q)
    ans = tok.encode(json.dumps([{"name":"move","arguments":{"path":optimal_path(mz)}}])) + [END_TOOL, IM_END]
    full = pids + ans
    L = min(len(full), T_FIXED)
    sft_ids[i, :L] = torch.tensor(full[:L])
    for pos in range(len(pids), L): sft_lab[i, pos] = full[pos]
sft_ids = sft_ids.cuda(); sft_lab = sft_lab.cuda()
compiled = torch.compile(model.forward, dynamic=False)
sft_opt = torch.optim.AdamW(params, lr=2e-4)
for ep in range(20):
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
    blk = ((it-1)//10) % NBLOCKS
    batch_cases = train_cases[blk*PROMPTS_PER_ITER:(blk+1)*PROMPTS_PER_ITER]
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
torch.save(state, "/tmp/bottest/rl_maze_trained.pt")
print("DONE saved /tmp/bottest/rl_maze_trained.pt", flush=True)
