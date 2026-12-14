import sys, json, random, time, copy, math
import torch
import torch.nn.functional as F
import numpy as np
from collections import deque
sys.path.insert(0, "/tmp/needle3-cuda")
sys.path.insert(0, "/tmp/bottest")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as promptlib

# Reward-only general navigation: NO gold actions anywhere.
# Stage A: format-only SFT (completion word = uniform random action).
# Stage B: GRPO on the action token; reward from env outcomes only
# (goal / key pickup / hazard fall / bump / BFS-graph potential delta).
# Envs procedurally randomized with variable mechanics (key+door, portals,
# hazards); sensors egocentric, visited marks only (no parent marker).

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-4
G = 4; MU = 1; BETA = 0.002; EPS = 0.2
T_FIXED = 256; MB = 32
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
SPREFIX = tok.encode("<think>\n\n</think>\n<tool_call>")
TOOLS = [{"name":"move","description":"Move one step through the maze. path is the move: right, forward, left or back (relative to your facing).","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]
DIRS = [(-1,0),(0,1),(1,0),(0,-1)]
RELS = ["right","forward","left","back"]
REL_ROT = [1,0,3,2]
COMP_PREFIX_STR = '[{"name": "move", "arguments": {"path": "'
COMP_PREFIX = tok.encode(COMP_PREFIX_STR)
CAND_IDS = []
for w in RELS:
    ids = tok.encode(COMP_PREFIX_STR + w)
    assert ids[:len(COMP_PREFIX)] == COMP_PREFIX, w
    CAND_IDS.append(ids[len(COMP_PREFIX)])
print("cand ids", CAND_IDS, flush=True)
CAND_IDS_T = torch.tensor(CAND_IDS, device="cuda")

def sgn(x): return (x>0) - (x<0)
def bearing_text(f, s):
    parts = []
    if f > 0: parts.append("ahead")
    elif f < 0: parts.append("behind")
    if s > 0: parts.append("right")
    elif s < 0: parts.append("left")
    return " and ".join(parts)

def query_ctx(ctx):
    st, f, s, has_key = ctx
    return (f"You are in a maze. Right cell: {st[0]}; Ahead cell: {st[1]}; Left cell: {st[2]}; Behind cell: {st[3]}; "
            "(# = wall, . = free and unvisited, o = free and visited, K = key, D = locked door, d = door you can open, P = portal, X = hazard that sends you back to the start, G = goal) "
            f"Key: {'yes' if has_key else 'no'}; Goal bearing: {bearing_text(f, s)}. "
            "Move one step. Call the move tool with path set to your move: right, forward, left or back.")

def prompt_ids(q):
    return [tok.bos_id] + tok.encode(promptlib.render("", json.dumps(TOOLS), q)) + SPREFIX

def make_wall(n, rng):
    r = np.random.default_rng(rng.randrange(2**31))
    p = rng.choice([0.18, 0.22, 0.26])
    w = r.random((n, n)) < p
    w[0,:] = True; w[-1,:] = True; w[:,0] = True; w[:,-1] = True
    w[1,1] = False
    return w

def bfs(wall, start, passable_extra=None):
    n = wall.shape[0]; dist = {start: 0}; par = {start: None}; q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and not wall[nr,nc] and (nr,nc) not in dist:
                dist[(nr,nc)] = dist[(r,c)]+1; par[(nr,nc)] = (r,c); q.append((nr,nc))
    return dist, par

class GameEnv:
    def __init__(self, wall, start, goal, door=None, key_cell=None, portals=None, hazards=None):
        self.wall = wall; self.start = start; self.goal = goal
        self.door = door; self.key_cell = key_cell
        self.portals = portals or {}; self.hazards = hazards or set()
        self.n = wall.shape[0]
        self.pos = start; self.heading = 1
        self.visited = {start}; self.has_key = False; self.key_taken = False
        self.bumps = 0; self.falls = 0; self.steps = 0; self.done = False
        self.portal_uses = 0; self.keys_got = 0
    def clone(self):
        e = GameEnv.__new__(GameEnv)
        e.wall = self.wall
        e.n = self.n; e.start = self.start; e.goal = self.goal
        e.door = self.door; e.key_cell = self.key_cell
        e.portals = self.portals; e.hazards = self.hazards
        e.pos = self.pos; e.heading = self.heading
        e.visited = set(self.visited); e.has_key = self.has_key; e.key_taken = self.key_taken
        e.bumps = self.bumps; e.falls = self.falls; e.steps = self.steps; e.done = self.done
        e.portal_uses = self.portal_uses; e.keys_got = self.keys_got
        return e
    def sensor_char(self, cell):
        r, c = cell
        if not (0 <= r < self.n and 0 <= c < self.n) or self.wall[r,c]: return "#"
        if cell == self.goal: return "G"
        if cell == self.door: return "d" if self.has_key else "D"
        if cell == self.key_cell and not self.key_taken: return "K"
        if cell in self.portals: return "P"
        if cell in self.hazards: return "X"
        if cell in self.visited: return "o"
        return "."
    def ctx(self):
        st = []
        for idx in range(4):
            d = DIRS[(self.heading + REL_ROT[idx]) % 4]
            st.append(self.sensor_char((self.pos[0]+d[0], self.pos[1]+d[1])))
        fwd = DIRS[self.heading]; rgt = DIRS[(self.heading+1) % 4]
        dr = self.goal[0]-self.pos[0]; dc = self.goal[1]-self.pos[1]
        f = dr*fwd[0] + dc*fwd[1]; s = dr*rgt[0] + dc*rgt[1]
        return (tuple(st), sgn(f), sgn(s), self.has_key)
    def dist_to_goal(self):
        start_state = (self.pos, self.has_key)
        dist = {start_state: 0}; q = deque([start_state])
        while q:
            (r, c), hk = q.popleft(); d = dist[((r,c), hk)]
            if (r,c) == self.goal: return d
            for dr, dc in DIRS:
                nr, nc = r+dr, c+dc
                if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr,nc]: continue
                if (nr,nc) == self.door and not hk: continue
                nhk = hk or ((nr,nc) == self.key_cell)
                arr = self.portals.get((nr,nc), (nr,nc))
                st2 = (arr, nhk)
                if st2 not in dist:
                    dist[st2] = d+1; q.append(st2)
        return 10**9
    def step_word(self, word):
        idx = RELS.index(word)
        ad = (self.heading + REL_ROT[idx]) % 4
        dr, dc = DIRS[ad]
        t = (self.pos[0]+dr, self.pos[1]+dc)
        r, c = t
        if not (0 <= r < self.n and 0 <= c < self.n) or self.wall[r,c] or (t == self.door and not self.has_key):
            self.bumps += 1
            return "bump"
        self.heading = ad; self.pos = t; self.steps += 1; self.visited.add(t)
        if t in self.hazards:
            self.falls += 1; self.pos = self.start; self.heading = 1; self.visited.add(self.start)
            return "hazard"
        ev = "move"
        if t in self.portals:
            self.pos = self.portals[t]; self.visited.add(self.pos); self.portal_uses += 1; ev = "portal"
        if self.pos == self.key_cell and not self.key_taken:
            self.key_taken = True; self.has_key = True; self.keys_got += 1; ev = "key"
        if self.pos == self.goal:
            self.done = True; return "goal"
        return ev

def make_env(rng, n, with_key=False, with_portal=False, n_haz=0):
    for attempt in range(60):
        wall = make_wall(n, rng)
        start = (1,1)
        dist, par = bfs(wall, start)
        if len(dist) < (n*n)//4: continue
        maxd = max(dist.values())
        cand = [c for c, d in dist.items() if d >= maxd*0.75 and c != start]
        goal = rng.choice(cand)
        door = None; key_cell = None
        if with_key:
            path = []; cur = goal
            while cur is not None:
                path.append(cur); cur = par[cur]
            path = path[2:-1]; rng.shuffle(path)
            found = False
            for cell in path:
                wall[cell] = True
                d2, _ = bfs(wall, start)
                wall[cell] = False
                if goal in d2: continue
                kcand = [c for c in d2 if d2[c] >= 3 and c != start]
                if not kcand: continue
                door = cell; key_cell = rng.choice(kcand); found = True; break
            if not found:
                if attempt < 20: continue
                with_key = False
        reserved = {start, goal, door, key_cell}
        portals = {}
        if with_portal:
            pcand = [c for c, d in dist.items() if d >= 3 and c not in reserved]
            if len(pcand) >= 2:
                a, b = rng.sample(pcand, 2)
                portals = {a: b, b: a}; reserved |= {a, b}
        hazards = set()
        if n_haz > 0:
            hcand = [c for c in dist if c not in reserved]
            hazards = set(rng.sample(hcand, min(n_haz, len(hcand))))
        return GameEnv(wall, start, goal, door, key_cell, portals, hazards)
    return None

def make_train_env(master_rng, git=0):
    it = master_rng.randrange(2**31)
    rng = random.Random(it)
    if git < 50:
        n = rng.choice([5,7])
        with_key = False; with_portal = False; n_haz = 0
    elif git < 90:
        n = rng.choice([7,9,11])
        with_key = False; with_portal = False; n_haz = 0
    else:
        n = rng.choice([11,13,15])
        with_key = rng.random() < 0.3; with_portal = rng.random() < 0.3; n_haz = rng.choice([0,0,2,4])
    e = make_env(rng, n, with_key, with_portal, n_haz)
    while e is None:
        e = make_env(rng, n, with_key, with_portal, n_haz)
    return e

def reward_of(d0, d1, ev, done):
    r = -0.02
    if d0 < 10**8 and d1 < 10**8:
        r += 0.3 * max(-1.0, min(1.0, float(d0-d1)))
    elif d0 >= 10**8 and d1 < 10**8:
        r += 0.3
    if ev == "key": r += 0.6
    elif ev == "portal": r += 0.15
    elif ev == "hazard": r -= 1.0
    elif ev == "bump": r -= 0.4
    if done: r += 2.0
    return r

# ----- model helpers (same conventions as maze11) -----
def sft_params():
    ps = []
    for L in model.layers:
        ps += [L["w_qkv"], L["w_gate"], L["out_proj"]]
    ps.append(model.head)
    for p in ps: p.requires_grad_(True)
    return ps
PARAMS = sft_params()
_opt = None
def snapshot():
    return [p.detach().clone() for p in PARAMS]
def swap_in(snap):
    with torch.no_grad():
        for p, s in zip(PARAMS, snap): p.data.copy_(s)

compiled = torch.compile(model.forward, dynamic=False)

def batch_ids(ctxs):
    seqs = [prompt_ids(query_ctx(c)) + COMP_PREFIX for c in ctxs]
    ids = torch.full((len(seqs), T_FIXED), tok.pad_id, dtype=torch.long)
    for i, sq in enumerate(seqs): ids[i, :len(sq)] = torch.tensor(sq)
    lens = [len(sq) for sq in seqs]
    return ids, lens

@torch.no_grad()
def word_probs(ctxs):
    # chunked to 32 rows for compiled stability
    out = []
    for b0 in range(0, len(ctxs), 32):
        chunk = ctxs[b0:b0+32]
        seqs = [prompt_ids(query_ctx(c)) + COMP_PREFIX for c in chunk]
        while len(seqs) < 32: seqs.append(seqs[-1])
        ids = torch.full((32, T_FIXED), tok.pad_id, dtype=torch.long)
        for i, sq in enumerate(seqs): ids[i, :len(sq)] = torch.tensor(sq)
        logits, _ = compiled(ids.cuda())
        for i, sq in enumerate(seqs[:len(chunk)]):
            cl = logits[i, len(sq)-1, CAND_IDS_T]
            out.append(torch.softmax(cl.float(), dim=-1))
    return out

def answer_ids(word):
    return tok.encode(json.dumps([{"name":"move","arguments":{"path":word}}]) + "</tool_call>")

def load_state(path):
    sd = torch.load(path, map_location="cuda")
    with torch.no_grad():
        model.head.data.copy_(sd["head"])
        for i, L in enumerate(model.layers):
            L["w_qkv"].data.copy_(sd[f"L{i}.w_qkv"]); L["w_gate"].data.copy_(sd[f"L{i}.w_gate"]); L["out_proj"].data.copy_(sd[f"L{i}.out_proj"])
RESUME = sys.argv[3] if len(sys.argv) > 3 else ""
# ----- Stage A: format-only SFT with uniform random words -----
print("[stageA] format-only SFT (random action words)", flush=True)
stage_rng = random.Random(424242)
for ep in range(0 if RESUME else 6):
    samples = []
    while len(samples) < 2048:
        e = make_train_env(stage_rng)
        for _ in range(64):
            if e.done: break
            w = stage_rng.choice(RELS)
            samples.append((e.ctx(), w))
            e.step_word(w)
    stage_rng.shuffle(samples)
    samples = samples[:2048]
    tot = 0.0; nb = 0; t0 = time.time()
    for bi in range(0, len(samples), MB):
        batch = samples[bi:bi+MB]
        seqs = []; labs = []
        for ctx, w in batch:
            p = prompt_ids(query_ctx(ctx))
            a = answer_ids(w)
            seq = (p + a)[:T_FIXED]
            lab = ([-100]*len(p) + a)[:T_FIXED]
            seqs.append(seq); labs.append(lab)
        ids = torch.full((MB, T_FIXED), tok.pad_id, dtype=torch.long)
        labt = torch.full((MB, T_FIXED), -100, dtype=torch.long)
        for i, (sq, lb) in enumerate(zip(seqs, labs)):
            ids[i, :len(sq)] = torch.tensor(sq); labt[i, :len(lb)] = torch.tensor(lb)
        logits, _ = compiled(ids.cuda())
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), labt[:, 1:].reshape(-1).cuda(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(PARAMS, 1.0)
        if _opt is None: _opt = torch.optim.AdamW(PARAMS, lr=5e-4)
        _opt.step(); _opt.zero_grad(set_to_none=True)
        tot += float(loss); nb += 1
    print(f"[stageA] epoch {ep+1} loss {tot/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)
if RESUME:
    load_state(RESUME)
    print(f"[stageA] resumed from {RESUME}", flush=True)
REF_SNAP = snapshot()
def save_state(path):
    sd = {"head": model.head.detach().cpu()}
    for i, L in enumerate(model.layers):
        sd[f"L{i}.w_qkv"] = L["w_qkv"].detach().cpu(); sd[f"L{i}.w_gate"] = L["w_gate"].detach().cpu(); sd[f"L{i}.out_proj"] = L["out_proj"].detach().cpu()
    torch.save(sd, path)
save_state("/tmp/bottest/rl_game7_sft.pt")
print("[stageA] saved rl_game7_sft.pt", flush=True)

# ----- eval suites (fixed held-out templates) -----
def make_eval_templates():
    suites = {}
    def forced(kind, seed0, count=8):
        out = []
        s = seed0
        while len(out) < count:
            rng = random.Random(s); s += 977
            if kind == "plain": e = make_env(rng, 21, False, False, 0)
            elif kind == "key": e = make_env(rng, 21, True, False, 0)
            elif kind == "portal": e = make_env(rng, 21, False, True, 0)
            elif kind == "hazard": e = make_env(rng, 21, False, False, 6)
            else: e = make_env(rng, 25, True, True, 4)
            if e is None: continue
            if kind == "key" and e.door is None: continue
            if kind == "portal" and not e.portals: continue
            if kind == "mixed" and (e.door is None or not e.portals): continue
            out.append(e)
        return out
    suites["plain"] = forced("plain", 910000)
    suites["key"] = forced("key", 920000)
    suites["portal"] = forced("portal", 930000)
    suites["hazard"] = forced("hazard", 940000)
    suites["mixed"] = forced("mixed", 950000)
    suites["plain13"] = []
    s = 960000
    while len(suites["plain13"]) < 8:
        rng = random.Random(s); s += 977
        e = make_env(rng, 13, False, False, 0)
        if e is not None: suites["plain13"].append(e)
    return suites

def eval_suite(templates, cap=500):
    envs = [t.clone() for t in templates]
    stuck = [0]*len(envs); lastvis = [len(e.visited) for e in envs]; dead = [False]*len(envs)
    for rnd in range(cap):
        act = [i for i, e in enumerate(envs) if not e.done and not dead[i]]
        if not act: break
        probs = word_probs([envs[i].ctx() for i in act])
        for j, i in enumerate(act):
            w = RELS[int(torch.argmax(probs[j]))]
            envs[i].step_word(w)
            if len(envs[i].visited) == lastvis[i]: stuck[i] += 1
            else: stuck[i] = 0; lastvis[i] = len(envs[i].visited)
            if stuck[i] > 120: dead[i] = True
    succ = sum(1 for e in envs if e.done)
    return succ, sum(e.steps for e in envs)/len(envs), sum(e.falls for e in envs), sum(e.keys_got for e in envs), sum(e.portal_uses for e in envs)

EVAL_T = make_eval_templates()
# random baseline (CPU)
rngb = random.Random(7); base = {}
for name, temps in EVAL_T.items():
    succ = 0
    for t in temps:
        e = t.clone()
        for _ in range(500):
            if e.done: break
            e.step_word(rngb.choice(RELS))
        succ += 1 if e.done else 0
    base[name] = succ
print("[eval random-baseline]", base, flush=True)

def run_eval(tag):
    parts = []; tot = 0
    for name, temps in EVAL_T.items():
        succ, avgsteps, falls, keys, ports = eval_suite(temps)
        tot += succ
        parts.append(f"{name} {succ}/8 falls={falls} keys={keys} portals={ports}")
    print(f"[eval {tag}] total {tot}/48 | " + " | ".join(parts), flush=True)
    return tot

def greedy_eval(n, with_key, with_portal, n_haz, seed0, cnt=16):
    envs = []; s_ = seed0
    while len(envs) < cnt:
        e = make_env(random.Random(s_), n, with_key, with_portal, n_haz); s_ += 977
        if e is not None: envs.append(e)
    cap = max(150, 30 * n)
    for step in range(cap):
        act = [e for e in envs if not e.done]
        if not act: break
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            e.step_word(RELS[int(torch.argmax(probs[j]))])
    return (sum(1 for e in envs if e.done), sum(e.keys_got for e in envs),
            sum(e.portal_uses for e in envs), sum(e.falls for e in envs))
best = run_eval("stageA")

# ----- Stage B: reward-only GRPO -----
print(f"[stageB] GRPO iters={ITERS} lr={LR} G={G} mu={MU} beta={BETA}", flush=True)
opt = torch.optim.AdamW(PARAMS, lr=LR)
master = random.Random(777000)
for it in range(1, ITERS+1):
    t0 = time.time()
    # collect states from current-policy sampled rollouts
    envs = [make_train_env(master, it) for _ in range(12)]
    pool = []
    lastkey = {}
    for step in range(200):
        act = [e for e in envs if not e.done]
        if not act: break
        for e in act:
            k = (e.pos, e.heading)
            if lastkey.get(id(e)) != k:
                pool.append(e.clone()); lastkey[id(e)] = k
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            if envs.index(e) < 6:
                w = RELS[int(torch.argmax(probs[j]))]
            else:
                w = RELS[torch.multinomial(probs[j], 1).item()]
            e.step_word(w)
    NST = 192
    if len(pool) > NST:
        idxs = master.sample(range(len(pool)), NST)
        states = [pool[i] for i in idxs]
    else:
        states = pool
    # old & ref probs
    probs_old = word_probs([e.ctx() for e in states])
    cur_snap = snapshot()
    swap_in(REF_SNAP)
    probs_ref = word_probs([e.ctx() for e in states])
    swap_in(cur_snap)
    del cur_snap
    # sample group actions, env rewards
    B = len(states)
    words = []; rewards = []
    for i, e in enumerate(states):
        ws = [0, 1, 2, 3]
        d0 = e.dist_to_goal()
        rs = []
        for wi in ws:
            c = e.clone()
            ev = c.step_word(RELS[int(wi)])
            d1 = 0 if c.done else c.dist_to_goal()
            rs.append(reward_of(d0, d1, ev, c.done))
        words.append(ws); rewards.append(rs)
    R = torch.tensor(rewards, dtype=torch.float32)
    A = (R - R.mean(dim=1, keepdim=True)) / (R.std(dim=1, keepdim=True, unbiased=True) + 1e-4)
    if it <= 2:
        print(f"[dbg] it{it} R nan={int(torch.isnan(R).sum())} min={float(R.min()):.3f} max={float(R.max()):.3f} Aabsmax={float(A.abs().max()):.2f}", flush=True)
    words_t = torch.tensor(words, dtype=torch.long)
    old_lp = torch.stack([torch.log(probs_old[i][words[i][j]] + 1e-12) for i in range(B) for j in range(G)]).reshape(B, G).detach()
    ref_lp = torch.stack([torch.log(probs_ref[i][words[i][j]] + 1e-12) for i in range(B) for j in range(G)]).reshape(B, G).detach()
    A = A.cuda(); old_lp = old_lp.cuda(); ref_lp = ref_lp.cuda()
    # expand batch ids xG
    ids_list = []
    for i, e in enumerate(states):
        ids_list.append(prompt_ids(query_ctx(e.ctx())) + COMP_PREFIX)
    lens = [len(s) for s in ids_list]
    ids = torch.full((B*G, T_FIXED), tok.pad_id, dtype=torch.long)
    for i, sq in enumerate(ids_list):
        for j in range(G):
            ids[i*G+j, :len(sq)] = torch.tensor(sq)
    ids = ids.cuda()
    pos_idx = torch.tensor(lens, device="cuda") - 1
    row_idx = torch.arange(B*G, device="cuda")
    loss_tot = 0.0; kl_tot = 0.0
    CH = 8  # states per microbatch chunk (32 rows with G=4)
    pre_snap = snapshot(); old_chunks = {}
    for m in range(MU):
        for s0 in range(0, B, CH):
            s1 = min(B, s0+CH); nb = s1-s0
            logits, _ = model.forward(ids[s0*G:s1*G])
            cand = logits[:, :, CAND_IDS_T]
            lp_all = torch.log_softmax(cand.float(), dim=-1)
            pidx = pos_idx[s0:s1].repeat_interleave(G)
            ridx = torch.arange(nb*G, device="cuda")
            pick = lp_all[ridx, pidx, words_t[s0:s1].reshape(-1).cuda()]
            lp = pick.reshape(nb, G)
            if m == 0: old_chunks[s0] = lp.detach().clone()
            ratio = torch.exp(lp - old_chunks[s0])
            coef2 = torch.clamp(ratio, 1-EPS, 1+EPS)
            surr = torch.min(ratio * A[s0:s1], coef2 * A[s0:s1])
            kdiff = torch.clamp(ref_lp[s0:s1] - lp, -3.0, 3.0)
            klk3 = torch.exp(kdiff) - kdiff - 1
            wgt = nb / B
            loss = (-surr.mean() + BETA * klk3.mean()) * wgt
            loss_tot += float((-surr.mean() + BETA * klk3.mean()).detach()) * wgt
            if it <= 2 and m == 0:
                print(f"[dbg] chunk s0={s0} lp[{float(lp.min()):.2f},{float(lp.max()):.2f}] ratio_max={float(ratio.max()):.3f} kl_max={float(klk3.max()):.3f} surr[{float(surr.min()):.2f},{float(surr.max()):.2f}]", flush=True)
            kl_tot += float(klk3.mean().detach()) * wgt
            loss.backward()
            del cand, lp_all, logits
        gn = torch.nn.utils.clip_grad_norm_(PARAMS, 1.0)
        if it <= 2:
            print(f"[dbg] it{it} mu{m} gradnorm={float(gn):.3f}", flush=True)
        if not math.isfinite(float(gn)):
            swap_in(pre_snap); opt.zero_grad(set_to_none=True)
            print(f"[grpo] it {it} NAN-GRAD skipped update", flush=True)
            break
        opt.step(); opt.zero_grad(set_to_none=True)
    print(f"[grpo] it {it} reward {float(R.mean()):.3f} loss {loss_tot/MU:.3f} kl {kl_tot/MU:.4f} pool {len(pool)} {time.time()-t0:.0f}s", flush=True)
    if it % 10 == 0 or it == ITERS:
        print(f"[geval] plain9 {greedy_eval(9, False, False, 0, 820000+it)} plain5 {greedy_eval(5, False, False, 0, 830000+it)}", flush=True)
        tot = run_eval(f"it{it}")
        if tot >= best:
            best = tot; save_state("/tmp/bottest/rl_game7_best.pt")
        save_state("/tmp/bottest/rl_game7_last.pt")
save_state("/tmp/bottest/rl_game7_trained.pt")
print(f"[done] best total {best}/48", flush=True)
