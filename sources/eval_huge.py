import sys, json, random, time, torch
import numpy as np
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

# Evaluator for rl_maze11 checkpoints on loopy mazes of growing size.
# Policy action = argmax over the 4 relative-move tokens after the forced
# JSON prefix (one forward pass per step, no full generation).

CKPT = sys.argv[1]; SUITE = sys.argv[2] if len(sys.argv) > 2 else "moderate"
T_FIXED = 256
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
state = torch.load(CKPT, map_location="cuda")
model.head.data.copy_(state["head"])
for i, Lw in enumerate(model.layers):
    for k in ("w_qkv", "w_gate", "out_proj"): Lw[k].data.copy_(state[f"L{i}.{k}"])
print("loaded", CKPT, flush=True)
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")
TOOLS = [{"name":"move","description":"Move one step through the maze. path is the move: right, forward, left or back (relative to your facing).","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]
DIRS = [(-1,0),(0,1),(1,0),(0,-1)]
RELS = ["right","forward","left","back"]
REL_ROT = [1,0,3,2]
def sgn(x): return (x>0) - (x<0)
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
for w in RELS:
    full = tok.encode('[{"name": "move", "arguments": {"path": "' + w + '"}}]')
    CAND_IDS.append(full[len(COMP_PREFIX)])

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
        self.visited = {start}; self.parent = {start: None}; self.bumps = 0
    def ctx(self):
        r, c = self.pos; gr, gc = self.goal
        hv = DIRS[self.heading]; rv = DIRS[(self.heading+1) % 4]
        f = sgn((gr-r)*hv[0] + (gc-c)*hv[1]); s = sgn((gr-r)*rv[0] + (gc-c)*rv[1])
        st = []
        for rel in range(4):
            d = (self.heading + REL_ROT[rel]) % 4
            dr, dc = DIRS[d]; nr, nc = r+dr, c+dc
            if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr, nc]: st.append("#")
            elif (nr, nc) == self.goal: st.append("G")
            elif self.parent.get(self.pos) == (nr, nc): st.append("*")
            elif (nr, nc) in self.visited: st.append("o")
            else: st.append(".")
        return (tuple(st), f, s)
    def step_rel(self, rel):
        d = (self.heading + REL_ROT[RELS.index(rel)]) % 4
        dr, dc = DIRS[d]; nr, nc = self.pos[0]+dr, self.pos[1]+dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr, nc]:
            self.bumps += 1; return False
        npos = (nr, nc)
        if npos not in self.visited:
            self.visited.add(npos); self.parent[npos] = self.pos
        self.pos = npos; self.heading = d
        return True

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
            chosen.append(RELS[int(cl.argmax())])
    return chosen

compiled1 = torch.compile(model.forward, dynamic=False)
_buf = torch.full((1, T_FIXED), tok.pad_id, dtype=torch.long)
@torch.no_grad()
def action1(ctx):
    sq = prompt_ids(query_ctx(ctx)) + COMP_PREFIX
    _buf[0, :] = tok.pad_id; _buf[0, :len(sq)] = torch.tensor(sq)
    logits, _ = compiled1(_buf.cuda())
    cl = logits[0, len(sq)-1, CAND_IDS]
    return RELS[int(cl.argmax())]

def rollout_single(wall, label, cap=600000):
    n = wall.shape[0]
    env = MazeEnv(wall, (1, 1), (n-2, n-2)); t0 = time.time(); last_ctx = None; same = 0
    for step in range(1, cap+1):
        ctx = env.ctx()
        rel = action1(ctx)
        if env.pos == last_ctx: same += 1
        else: same = 0; last_ctx = env.pos
        if same > 5:
            print(f"[{label}] LOOP-FAIL step {step} bumps {env.bumps}", flush=True); return False
        env.step_rel(rel)
        if env.pos == env.goal:
            print(f"[{label}] REACHED steps {step} bumps {env.bumps} visited {len(env.visited)} {time.time()-t0:.0f}s", flush=True)
            return True
        if step % 5000 == 0:
            print(f"[{label}] step {step} pos {env.pos} bumps {env.bumps} {time.time()-t0:.0f}s", flush=True)
    print(f"[{label}] CAP-FAIL steps {cap} bumps {env.bumps}", flush=True)
    return False

compiled16 = torch.compile(model.forward, dynamic=False)
@torch.no_grad()
def batch_actions16(ctxs):
    seqs = [prompt_ids(query_ctx(c)) + COMP_PREFIX for c in ctxs]
    while len(seqs) < 16: seqs.append(seqs[-1])
    ids = torch.full((16, T_FIXED), tok.pad_id, dtype=torch.long)
    for i, sq in enumerate(seqs): ids[i, :len(sq)] = torch.tensor(sq)
    logits, _ = compiled16(ids.cuda())
    out = []
    for i, sq in enumerate(seqs[:len(ctxs)]):
        cl = logits[i, len(sq)-1, CAND_IDS]
        out.append(RELS[int(cl.argmax())])
    return out

def rollout_batch(envs, label, cap=30000):
    steps = [0]*len(envs); t0 = time.time()
    last = [None]*len(envs); same = [0]*len(envs); dead = [False]*len(envs)
    for rnd in range(cap):
        act = [i for i, e in enumerate(envs) if e.pos != e.goal and not dead[i]]
        if not act: break
        ctxs = [envs[i].ctx() for i in act]
        rels = batch_actions16(ctxs)
        for j, i in enumerate(act):
            if envs[i].pos == last[i]: same[i] += 1
            else: same[i] = 0; last[i] = envs[i].pos
            if same[i] > 3:
                dead[i] = True; print(f"[{label}] env {i} LOOP-DEAD at step {steps[i]} bumps {envs[i].bumps}", flush=True); continue
            envs[i].step_rel(rels[j]); steps[i] += 1
        if rnd % 250 == 0:
            okc = sum(1 for e in envs if e.pos == e.goal)
            print(f"[{label}] round {rnd} reached {okc}/{len(envs)} maxsteps {max(steps)} {time.time()-t0:.0f}s", flush=True)
    ok = sum(1 for e in envs if e.pos == e.goal)
    print(f"[{label}] reached {ok}/{len(envs)} steps {steps} bumps {[e.bumps for e in envs]} {time.time()-t0:.0f}s", flush=True)
    return ok

if SUITE == "moderate":
    envs = []
    for sd in range(4):
        envs.append(MazeEnv(make_randwall(31, 0.25, 1000+sd), (1,1), (29,29)))
        envs.append(MazeEnv(make_randwall(51, 0.22, 2000+sd), (1,1), (49,49)))
        envs.append(MazeEnv(make_cellmaze(20, 0.15, 3000+sd), (1,1), (39,39)))
        envs.append(MazeEnv(make_cellmaze(40, 0.10, 4000+sd), (1,1), (79,79)))
    rollout_batch(envs, "moderate-mix16", cap=30000)
elif SUITE == "huge1000":
    rollout_single(make_randwall(1000, 0.22, 123), "randwall1000-p22")
    rollout_single(make_randwall(1000, 0.30, 123), "randwall1000-p30")
elif SUITE == "cell250":
    rollout_single(make_cellmaze(250, 0.10, 99), "cellC250-grid501")
elif SUITE == "cell500":
    rollout_single(make_cellmaze(500, 0.10, 99), "cellC500-grid1001")
elif SUITE == "cell1000":
    rollout_single(make_cellmaze(1000, 0.10, 99), "cellC1000-grid2001")
print("EVAL_DONE", flush=True)
