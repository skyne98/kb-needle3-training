import re, py_compile, sys
src = open('/tmp/bottest/rl_game5.py').read()
fails = []
def rep(text, old, new, tag):
    c = text.count(old)
    if c != 1:
        fails.append(f"{tag}: count={c}")
        return text
    return text.replace(old, new)

# --- prompt / ctx ---
src = rep(src, "    st, f, s, has_key = ctx", "    st, f, s, has_key, switch_on = ctx", "unpack")
src = rep(src, "X = hazard that sends you back to the start, G = goal) ",
               "X = hazard that sends you back to the start, T = closed gate, t = open gate, S = switch that opens gates, G = goal) ", "legend")
src = rep(src, """f"Key: {'yes' if has_key else 'no'}; Goal bearing: {bearing_text(f, s)}. \"""",
               """f"Key: {'yes' if has_key else 'no'}; Switch: {'yes' if switch_on else 'no'}; Goal bearing: {bearing_text(f, s)}. \"""", "promptline")
# --- GameEnv ---
src = rep(src, "def __init__(self, wall, start, goal, door=None, key_cell=None, portals=None, hazards=None):",
               "def __init__(self, wall, start, goal, door=None, key_cell=None, portals=None, hazards=None, switch_cell=None, gates=None):", "init")
src = rep(src, "        self.portals = portals or {}; self.hazards = hazards or set()",
               "        self.portals = portals or {}; self.hazards = hazards or set()\n        self.switch_cell = switch_cell; self.gates = gates or set()", "initfields")
src = rep(src, "        self.portal_uses = 0; self.keys_got = 0",
               "        self.portal_uses = 0; self.keys_got = 0; self.switches_pressed = 0\n        self.switch_on = False", "initcounters")
src = rep(src, "        e.portal_uses = self.portal_uses; e.keys_got = self.keys_got",
               "        e.portal_uses = self.portal_uses; e.keys_got = self.keys_got\n        e.switch_cell = self.switch_cell; e.gates = self.gates\n        e.switch_on = self.switch_on; e.switches_pressed = self.switches_pressed", "clone")
src = rep(src, '        if cell in self.hazards: return "X"',
               '        if cell in self.hazards: return "X"\n        if cell in self.gates and not self.switch_on: return "T"\n        if cell == self.switch_cell and not self.switch_on: return "S"', "sensor")
src = rep(src, "        return (tuple(st), sgn(f), sgn(s), self.has_key)",
               "        return (tuple(st), sgn(f), sgn(s), self.has_key, self.switch_on)", "ctx")
old_dist = """        start_state = (self.pos, self.has_key)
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
                    dist[st2] = d+1; q.append(st2)"""
new_dist = """        start_state = (self.pos, self.has_key, self.switch_on)
        dist = {start_state: 0}; q = deque([start_state])
        while q:
            (r, c), hk, sw = q.popleft(); d = dist[((r,c), hk, sw)]
            if (r,c) == self.goal: return d
            for dr, dc in DIRS:
                nr, nc = r+dr, c+dc
                if not (0 <= nr < self.n and 0 <= nc < self.n) or self.wall[nr,nc]: continue
                if (nr,nc) == self.door and not hk: continue
                if (nr,nc) in self.gates and not sw: continue
                nhk = hk or ((nr,nc) == self.key_cell)
                nsw = sw or ((nr,nc) == self.switch_cell)
                arr = self.portals.get((nr,nc), (nr,nc))
                st2 = (arr, nhk, nsw)
                if st2 not in dist:
                    dist[st2] = d+1; q.append(st2)"""
src = rep(src, old_dist, new_dist, "dist")
src = rep(src, "or (t == self.door and not self.has_key):",
               "or (t == self.door and not self.has_key) or (t in self.gates and not self.switch_on):", "bump")
src = rep(src, """        if t in self.portals:
            self.pos = self.portals[t]; self.visited.add(self.pos); self.portal_uses += 1; ev = "portal\"""",
               """        if t in self.portals:
            self.pos = self.portals[t]; self.visited.add(self.pos); self.portal_uses += 1; ev = "portal"
        if self.pos == self.switch_cell and not self.switch_on:
            self.switch_on = True; self.switches_pressed += 1; ev = "switch\"""", "switchev")
# --- make_env ---
src = rep(src, "def make_env(rng, n, with_key=False, with_portal=False, n_haz=0):",
               "def make_env(rng, n, with_key=False, with_portal=False, n_haz=0, with_switch=False):", "makesig")
switch_block = """        switch_cell = None; gates = set()
        if with_switch:
            path = []; cur = goal
            while cur is not None:
                path.append(cur); cur = par[cur]
            path = path[2:-1]; rng.shuffle(path)
            found = False
            for cell in path:
                if cell == door or cell == key_cell: continue
                wall[cell] = True
                d2, _ = bfs(wall, start)
                wall[cell] = False
                if goal in d2: continue
                scand = [c for c in d2 if d2[c] >= 3 and c != start and c != key_cell and c != door]
                if not scand: continue
                switch_cell = rng.choice(scand); gates = {cell}; found = True; break
            if not found:
                if attempt < 20: continue
                with_switch = False
        reserved = {start, goal, door, key_cell} | gates | ({switch_cell} if switch_cell else set())"""
src = rep(src, "        reserved = {start, goal, door, key_cell}", switch_block, "switchplace")
src = rep(src, "        return GameEnv(wall, start, goal, door, key_cell, portals, hazards)",
               "        return GameEnv(wall, start, goal, door, key_cell, portals, hazards, switch_cell, gates)", "makeret")
# --- reward ---
src = rep(src, '    if ev == "key": r += 0.6',
               '    if ev == "key": r += 0.6\n    elif ev == "switch": r += 0.6', "reward")
# --- eval suites ---
src = rep(src, """            elif kind == "hazard": e = make_env(rng, 21, False, False, 6)
            else: e = make_env(rng, 25, True, True, 4)""",
               """            elif kind == "hazard": e = make_env(rng, 21, False, False, 6)
            elif kind == "switch": e = make_env(rng, 21, False, False, 0, True)
            elif kind == "switchmix": e = make_env(rng, 25, True, True, 4, True)
            else: e = make_env(rng, 25, True, True, 4)""", "forcedkinds")
src = rep(src, '            if kind == "mixed" and (e.door is None or not e.portals): continue',
               '            if kind == "mixed" and (e.door is None or not e.portals): continue\n            if kind == "switch" and e.switch_cell is None: continue\n            if kind == "switchmix" and (e.switch_cell is None or e.door is None or not e.portals): continue', "forcedchecks")
src = rep(src, '    suites["mixed"] = forced("mixed", 950000)',
               '    suites["mixed"] = forced("mixed", 950000)\n    suites["switch"] = forced("switch", 970000)\n    suites["switchmix"] = forced("switchmix", 980000)', "suitesadd")
src = rep(src, "sum(e.portal_uses for e in envs)\n\nEVAL_T", "sum(e.portal_uses for e in envs), sum(e.switches_pressed for e in envs)\n\nEVAL_T", "evalret")
src = rep(src, "        succ, avgsteps, falls, keys, ports = eval_suite(temps)",
               "        succ, avgsteps, falls, keys, ports, switches = eval_suite(temps)", "evalunpack")
src = rep(src, 'portals={ports}")', 'portals={ports} switches={switches}")', "evalprint")
src = rep(src, 'total {tot}/48', 'total {tot}/64', "evaltot")
# --- greedy_eval ---
src = rep(src, "def greedy_eval(n, with_key, with_portal, n_haz, seed0, cnt=16):",
               "def greedy_eval(n, with_key, with_portal, n_haz, seed0, cnt=16, with_switch=False):", "gevalsig")
src = rep(src, "        e = make_env(random.Random(s_), n, with_key, with_portal, n_haz); s_ += 977",
               "        e = make_env(random.Random(s_), n, with_key, with_portal, n_haz, with_switch); s_ += 977", "gevalmake")
src = rep(src, "            sum(e.portal_uses for e in envs), sum(e.falls for e in envs))",
               "            sum(e.portal_uses for e in envs), sum(e.falls for e in envs), sum(e.switches_pressed for e in envs))", "gevalret")

lines = src.splitlines(keepends=True)
bidx = next(i for i, l in enumerate(lines) if l.startswith('best = run_eval("stageA")'))
assert "def greedy_eval" in "".join(lines[:bidx])
head = "".join(lines[:bidx + 1])
print("head lines:", bidx + 1)

# --- stage B from game9b, adapted ---
b9 = open('/tmp/bottest/rl_game9b.py').read()
stageb = b9[b9.index("# ----- Stage B9"):]
newladder = """LADDER = [
    (13, False, False, 0, False),
    (13, False, False, 0, True),
    (13, True, False, 0, True),
    (13, False, True, 0, True),
    (15, True, True, 2, True),
    (21, True, True, 4, True),
]"""
stageb2, nsub = re.subn(r"LADDER = \[.*?\n\]", newladder, stageb, count=1, flags=re.S)
if nsub != 1: fails.append(f"ladder: sub={nsub}")
stageb = stageb2
stageb = rep(stageb, "stage_idx = 7", "best_tot10 = -1\nstage_idx = 0", "stageidx")
stageb = rep(stageb, "def collect_pool(n, wk, wp, nh, cap):", "def collect_pool(n, wk, wp, nh, ws, cap):", "pooldef")
stageb = rep(stageb, "e = make_env(random.Random(master9.randrange(2**31)), n, wk, wp, nh)",
                     "e = make_env(random.Random(master9.randrange(2**31)), n, wk, wp, nh, ws)", "poolmake")
stageb = rep(stageb, "kk = (e.pos, e.heading, e.has_key)", "kk = (e.pos, e.heading, e.has_key, e.switch_on)", "pooldedupe")
stageb = rep(stageb, "    n, wk, wp, nh = LADDER[min(stage_idx, len(LADDER) - 1)]",
                     "    n, wk, wp, nh, ws = LADDER[min(stage_idx, len(LADDER) - 1)]", "loopunpack")
stageb = rep(stageb, "    pool = collect_pool(n, wk, wp, nh, cap)", "    pool = collect_pool(n, wk, wp, nh, ws, cap)", "poolcall")
stageb = rep(stageb, "succ, keys, ports, falls = greedy_eval(n, wk, wp, nh, 710000 + rnd * 131)",
                     "succ, keys, ports, falls, switches = greedy_eval(n, wk, wp, nh, 710000 + rnd * 131, with_switch=ws)", "gevalcall")
stageb = rep(stageb, "haz={nh} pool=", "haz={nh} switch={int(ws)} pool=", "rndprint")
stageb = rep(stageb, "falls={falls} ", "falls={falls} switches={switches} ", "rndprint2")
stageb = rep(stageb, "/tmp/bottest/rl_game9_last.pt", "/tmp/bottest/rl_game10_last.pt", "savelast")
stageb = rep(stageb, "/tmp/bottest/rl_game9_stage{stage_idx}.pt", "/tmp/bottest/rl_game10_stage{stage_idx}.pt", "savestage")
stageb = rep(stageb, "/tmp/bottest/rl_game9_trained.pt", "/tmp/bottest/rl_game10_trained.pt", "savetrained")
stageb = rep(stageb, """    if rnd % 10 == 0:
        run_eval(f"rnd{rnd}")""",
"""    if rnd % 3 == 0:
        tot10 = run_eval(f"rnd{rnd}")
        if tot10 > best_tot10:
            best_tot10 = tot10
            save_state("/tmp/bottest/rl_game10_best.pt")
            print(f"[distill] NEW BEST suites={tot10}/64 saved rl_game10_best.pt", flush=True)""", "bestsave")

if fails:
    print("FAILURES:")
    for f in fails: print(" ", f)
    sys.exit(1)
out = head + "\n" + stageb
open('/tmp/bottest/rl_game10.py', 'w').write(out)
py_compile.compile('/tmp/bottest/rl_game10.py', doraise=True)
print("OK wrote rl_game10.py lines=", out.count(chr(10)))
