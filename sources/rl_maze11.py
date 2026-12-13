import sys, json, random, time, torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0, "/tmp/needle3-cuda")
sys.path.insert(0, "/tmp/bottest")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# Huge loopy-maze navigation as a LOCAL DFS policy with robot sensors.
# Sensors per step (all relative to heading, 1 token each):
#   neighbour cells (right/ahead/left/behind): # wall, . free-unvisited,
#   o free-visited, * DFS-tree parent (trail back), G goal.
#   Goal bearing: sign of forward/right components (ahead/behind + right/left).
# Rule (oracle-validated): G first; else unvisited goal-aligned in fixed rel
# order right>forward>left>back; else any unvisited; else parent *.
# This is depth-first search on the grid graph: reaches the goal in ANY
# connected maze (perfect or loopy), with visited+parent sensors making
# branch mistakes non-fatal. Trained with SFT on synthetic local contexts
# (uniform over the factorized state space) + fresh loopy-maze trajectories.

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 36
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 6e-4
T_FIXED = 256; MB = 32
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
END_TOOL = tok.p2id["</tool_call>"]; IM_END = tok.p2id["<|im_end|>"]
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")
TOOLS = [{"name":"move","description":"Move one step through the maze. path is the move: right, forward, left or back (relative to your facing).","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]
DIRS = [(-1,0),(0,1),(1,0),(0,-1)]  # U R D L clockwise
RELS = ["right","forward","left","back"]  # relative order used everywhere
REL_ROT = [1,0,3,2]  # heading offset for each rel in RELS order
CAND_WORDS = ["right","forward","left","back"]

def sgn(x): return (x>0) - (x<0)

def gold_rel(ctx):
    st, f, s = ctx
    if "G" in st: return RELS[st.index("G")]
    aligned = set()
    if f > 0: aligned.add("forward")
    if f < 0: aligned.add("back")
    if s > 0: aligned.add("right")
    if s < 0: aligned.add("left")
    for rel in RELS:
        if st[RELS.index(rel)] == "." and rel in aligned: return rel
    for rel in RELS:
        if st[RELS.index(rel)] == ".": return rel
    if "*" in st: return RELS[st.index("*")]
    for rel in RELS:
        if st[RELS.index(rel)] == "o": return rel
    return "forward"

def bearing_text(f, s):
    parts = []
    if f > 0: parts.append("ahead")
    elif f < 0: parts.append("behind")
    if s > 0: parts.append("right")
    elif s < 0: parts.append("left")
    return " and ".join(parts)

def query_ctx(ctx):
    st, f, s = ctx
    return (f"You are in a maze. Right cell: {st[0]}; Ahead cell: {st[1]}; Left cell: {st[2]}; Behind cell: {st[3]}; "
            "(# = wall, . = free and unvisited, o = free and visited, * = your trail back, G = goal) "
            f"Goal bearing: {bearing_text(f, s)}. "
            "Move one step: onto G if present; else to an unvisited cell toward the goal if one is there; "
            "else to any unvisited cell; else back along your trail. "
            "Call the move tool with path set to your move: right, forward, left or back.")

def prompt_ids(q):
    return [tok.bos_id] + tok.encode(prompt.render("", json.dumps(TOOLS), q)) + SPREFIX

COMP_PREFIX = tok.encode('[{"name": "move", "arguments": {"path": "')
CAND_IDS = []
for w in CAND_WORDS:
    full = tok.encode('[{"name": "move", "arguments": {"path": "' + w + '"}}]')
    CAND_IDS.append(full[len(COMP_PREFIX)])
print("cand ids", CAND_IDS, "prompt tokens", len(prompt_ids(query_ctx(((".", "#", "o", "*"), 1, -1)))), flush=True)

def synthetic_ctx(rng):
    st = [None]*4
    parent_rel = rng.randrange(4) if rng.random() < 0.78 else None
    if parent_rel is not None: st[parent_rel] = "*"
    if rng.random() < 0.18:
        cands = [i for i in range(4) if st[i] is None]
        if cands: st[rng.choice(cands)] = "G"
    mode = rng.random()
    for i in range(4):
        if st[i] is not None: continue
        if mode < 0.12:
            st[i] = "#" if rng.random() < 0.7 else "o"
        elif mode < 0.17:
            st[i] = "."
        else:
            r = rng.random()
            st[i] = "#" if r < 0.42 else ("." if r < 0.78 else "o")
    if "." not in st and "*" not in st and "G" not in st:
        cands = [i for i in range(4) if st[i] != "G"]
        st[rng.choice(cands)] = "."
    combos = [(1,0),(-1,0),(0,1),(0,-1)]*2 + [(1,1),(1,-1),(-1,1),(-1,-1)]*3
    f, s = rng.choice(combos)
    return (tuple(st), f, s)

# ---------- maze generators (numpy wall arrays) ----------
def make_randwall(n, pwall, seed):
    rng = np.random.default_rng(seed)
    wall = rng.random((n, n)) < pwall
    wall[0, :] = wall[-1, :] = True; wall[:, 0] = wall[:, -1] = True
    wall[1, 1] = False; wall[n-2, n-2] = False
    return wall

def make_cellmaze(C, loop_q, seed):
    rng = random.Random(seed); n = 2*C+1
    wall = np.ones((n, n), dtype=bool)
    seen = [[False]*C for _ in range(C)]
    stack = [(0, 0)]; seen[0][0] = True; wall[1, 1] = False
    while stack:
        r, c = stack[-1]; nbrs = []
        for dr, dc in DIRS:
            nr, nc = r+dr, c+dc
            if 0 <= nr < C and 0 <= nc < C and not seen[nr][nc]: nbrs.append((nr, nc, dr, dc))
        if not nbrs: stack.pop(); continue
        nr, nc, dr, dc = rng.choice(nbrs)
        wall[1+2*r+dr, 1+2*c+dc] = False; wall[1+2*nr, 1+2*nc] = False
        seen[nr][nc] = True; stack.append((nr, nc))
    if loop_q > 0:
        for r in range(1, n-1):
            for c in range(1, n-1):
                if wall[r, c]:
                    horiz = (not wall[r, c-1]) and (not wall[r, c+1]) and r % 2 == 1
                    vert = (not wall[r-1, c]) and (not wall[r+1, c]) and c % 2 == 1
                    if (horiz or vert) and rng.random() < loop_q: wall[r, c] = False
    return wall

class MazeEnv:
    def __init__(self, wall, start, goal):
        self.wall = wall; self.n = wall.shape[0]
        self.pos = start; self.goal = goal; self.heading = 1
        self.visited = {start}; self.parent = {start: None}
    def ctx(self):
        r, c = self.pos; gr, gc = self.goal
        hv = DIRS[self.heading]; rv = DIRS[(self.heading+1) % 4]
        f = sgn((gr-r)*hv[0] + (gc-c)*hv[1]); s = sgn((gr-r)*rv[0] + (gc-c)*rv[1])
        st = []
        for rel in range(4):
            d = (self.heading + REL_ROT[rel]) % 4
            dr, dc = DIRS[d]; nr, nc = r+dr, c+dc
            if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr, nc]:
                st.append("#")
            elif (nr, nc) == self.goal: st.append("G")
            elif self.parent.get(self.pos) == (nr, nc): st.append("*")
            elif (nr, nc) in self.visited: st.append("o")
            else: st.append(".")
        return (tuple(st), f, s)
    def step_rel(self, rel):
        d = (self.heading + REL_ROT[RELS.index(rel)]) % 4
        dr, dc = DIRS[d]; nr, nc = self.pos[0]+dr, self.pos[1]+dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr, nc]: return False
        npos = (nr, nc)
        if npos not in self.visited:
            self.visited.add(npos); self.parent[npos] = self.pos
        self.pos = npos; self.heading = d
        return True  # False only on wall bump; goal checked via env.pos == env.goal

def collect_traj(wall, rng, cap=4000, perturb=0.12):
    n = wall.shape[0]
    env = MazeEnv(wall, (1, 1), (n-2, n-2)); cases = []
    for _ in range(cap):
        if env.pos == env.goal: break
        ctx = env.ctx(); st = ctx[0]
        if "." not in st and "*" not in st and "G" not in st: break
        cases.append(ctx)
        rel = gold_rel(ctx)
        if rng.random() < perturb:
            unvis = [RELS[i] for i in range(4) if st[i] in ".G"]
            if unvis: rel = rng.choice(unvis)
        if not env.step_rel(rel): break
    return cases

def fresh_traj_cases(seed, want=1024):
    rng = random.Random(seed); out = []
    si = seed
    while len(out) < want:
        si += 1; r = random.Random(si)
        kind = r.random()
        if kind < 0.5:
            n = r.choice([15, 25, 41]); p = r.choice([0.18, 0.25, 0.32])
            wall = make_randwall(n, p, si)
        else:
            C = r.choice([6, 10, 16, 24]); q = r.choice([0.0, 0.12, 0.25])
            wall = make_cellmaze(C, q, si)
        cases = collect_traj(wall, r)
        if len(cases) > 64:
            out += r.sample(cases, 64)
    return out[:want]

@torch.no_grad()
def batch_actions(ctxs, chunk=32):
    chosen = []
    for i0 in range(0, len(ctxs), chunk):
        part = ctxs[i0:i0+chunk]
        seqs = [prompt_ids(query_ctx(c)) + COMP_PREFIX for c in part]
        ids = torch.full((len(part), T_FIXED), tok.pad_id, dtype=torch.long)
        for i, sq in enumerate(seqs): ids[i, :len(sq)] = torch.tensor(sq)
        logits, _ = model.forward(ids.cuda())
        for i, sq in enumerate(seqs):
            cl = logits[i, len(sq)-1, CAND_IDS]
            chosen.append(CAND_WORDS[int(cl.argmax())])
    return chosen

def eval_synthetic(ctxs, tag):
    pred = batch_actions(ctxs); ok = 0; wallbad = 0; trailbad = 0
    for c, p in zip(ctxs, pred):
        if p == gold_rel(c): ok += 1
        st = c[0][RELS.index(p)]
        if st == "#": wallbad += 1
        if st == "o" and gold_rel(c) in (".", "*") : trailbad += 1
    print(f"[eval {tag}] synth-acc {ok}/{len(ctxs)} wall-choice {wallbad} visited-choice-err {trailbad}", flush=True)
    return ok

def save_state(path_out):
    state = {"head": model.head.detach().cpu()}
    for i, Lw in enumerate(model.layers):
        for k in ("w_qkv", "w_gate", "out_proj"): state[f"L{i}.{k}"] = Lw[k].detach().cpu()
    torch.save(state, path_out)

# ---------- SFT ----------
params = []
for Lw in model.layers:
    for k in ("w_qkv", "w_gate", "out_proj"):
        Lw[k].requires_grad_(True); params.append(Lw[k])
model.head.requires_grad_(True); params.append(model.head)
compiled = torch.compile(model.forward, dynamic=False)
sft_opt = torch.optim.AdamW(params, lr=LR)

rng0 = random.Random(777000)
eval_ctxs = [synthetic_ctx(rng0) for _ in range(1024)]
print(f"start SFT epochs={EPOCHS} lr={LR}", flush=True)
for ep in range(EPOCHS):
    rng = random.Random(40000+ep*977)
    cases = [synthetic_ctx(rng) for _ in range(2048)] + fresh_traj_cases(50000+ep*131)
    rng.shuffle(cases)
    ids = torch.full((len(cases), T_FIXED), tok.pad_id, dtype=torch.long)
    lab = torch.full((len(cases), T_FIXED), -100, dtype=torch.long)
    for i, ctx in enumerate(cases):
        pids = prompt_ids(query_ctx(ctx))
        ans = tok.encode(json.dumps([{"name":"move","arguments":{"path":gold_rel(ctx)}}])) + [END_TOOL, IM_END]
        full = pids + ans; L = min(len(full), T_FIXED)
        ids[i, :L] = torch.tensor(full[:L])
        for p in range(len(pids), L): lab[i, p] = full[p]
    ids = ids.cuda(); lab = lab.cuda()
    tot = 0.0; t0 = time.time()
    for mb0 in range(0, len(cases), MB):
        sl = slice(mb0, mb0+MB)
        lg, _ = compiled(ids[sl])
        lp = F.log_softmax(lg[:, :-1].float(), -1)
        lb = lab[sl, 1:]; m = lb != -100
        tok_lp = lp.gather(2, lb.clamp(min=0)[:, :, None]).squeeze(2)
        loss = -(tok_lp*m).sum()/m.sum()
        sft_opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); sft_opt.step()
        tot += float(loss.detach())
    print(f"[sft] epoch {ep+1} loss {tot:.3f} {time.time()-t0:.0f}s", flush=True)
    if (ep+1) % 6 == 0 or ep == EPOCHS-1:
        eval_synthetic(eval_ctxs, f"ep{ep+1}")
        save_state(f"/tmp/bottest/rl_maze11_ep{ep+1}.pt")
        print(f"saved checkpoint ep{ep+1}", flush=True)
save_state("/tmp/bottest/rl_maze11_trained.pt")
print("DONE saved /tmp/bottest/rl_maze11_trained.pt", flush=True)
