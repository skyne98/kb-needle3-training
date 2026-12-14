import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game5.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
CKPT = os.environ.get("CKPT", "/tmp/bottest/rl_game9_last.pt")
load_state(CKPT)
print("[diag9] loaded", CKPT, flush=True)

def run_suite(label, n, wk, wp, nh, cnt=32, seed0=555000, greedy=True):
    envs = []; s = seed0
    while len(envs) < cnt:
        e = make_env(random.Random(s), n, wk, wp, nh); s += 131
        if e is not None: envs.append(e)
    cap = 30 * n
    for step in range(cap):
        act = [e for e in envs if not e.done]
        if not act: break
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            if greedy:
                wi = int(torch.argmax(probs[j]))
            else:
                wi = int(torch.multinomial(probs[j], 1))
            e.step_word(RELS[wi])
    done = sum(1 for e in envs if e.done)
    keys = sum(len(getattr(e, "keys", []) or []) for e in envs)
    portals = sum(getattr(e, "n_portal", 0) for e in envs)
    falls = sum(getattr(e, "falls", 0) for e in envs)
    print(f"[diag9] {label}: done {done}/{cnt} keys={keys} portals={portals} falls={falls} {'greedy' if greedy else 'sampled'}", flush=True)
    return done

suites = [
    ("plain5", 5, False, False, 0),
    ("plain9", 9, False, False, 0),
    ("plain13", 13, False, False, 0),
    ("plain21", 21, False, False, 0),
    ("key13", 13, True, False, 0),
    ("portal13", 13, False, True, 0),
    ("hazard13", 13, False, False, 2),
    ("mixed25", 25, True, True, 2),
]
tot = 0
for i, (label, n, wk, wp, nh) in enumerate(suites):
    tot += run_suite(label, n, wk, wp, nh, cnt=32, seed0=555000 + i * 100003, greedy=True)
print(f"[diag9] GREEDY TOTAL {tot}/256", flush=True)
run_suite("plain13", 13, False, False, 0, cnt=32, seed0=777000, greedy=False)
run_suite("plain21", 21, False, False, 0, cnt=32, seed0=778000, greedy=False)
