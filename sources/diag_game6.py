import sys, os, textwrap
sys.argv = ["x", "999", "3e-4"]
src = open('/tmp/bottest/rl_game5.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
load_state("/tmp/bottest/rl_game1_sft.pt")
REF_SNAP = snapshot()
print("[dbg6] stageA loaded", flush=True)
# fixed validation states
def build_val():
    rng = random.Random(424242)
    envs = []
    while len(envs) < 32:
        n = rng.choice([5, 7])
        e = make_env(random.Random(rng.randrange(2**31)), n, False, False, 0)
        if e is not None: envs.append(e)
    pool = []
    for step in range(200):
        act = [e for e in envs if not e.done]
        if not act: break
        for e in act: pool.append(e.clone())
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            e.step_word(RELS[int(torch.multinomial(probs[j], 1))])
    rng.shuffle(pool)
    return pool[:96]
VAL = build_val()
def val_expected():
    tot = 0.0
    for e in VAL:
        p = word_probs([e.ctx()])[0]
        d0 = e.dist_to_goal()
        s = 0.0
        for wi in range(4):
            c = e.clone()
            ev = c.step_word(RELS[wi])
            d1 = 0 if c.done else c.dist_to_goal()
            s += float(p[wi]) * reward_of(d0, d1, ev, c.done)
        tot += s
    return tot / len(VAL)
e0 = make_env(random.Random(910000), 5, False, False, 0)
def trial0_back():
    p = word_probs([e0.ctx()])[0]
    return round(float(p[3]), 3)
print(f"[dbg6] BEFORE val={val_expected():.4f} trial0_back={trial0_back()}", flush=True)
# extract stageB header + loop body
start = src.find("# ----- Stage B")
endloop = src.find('save_state("/tmp/bottest/rl_game5_trained.pt")')
seg = src[start:endloop]
hdr, body = seg.split("for it in range(1, ITERS+1):", 1)
exec(hdr, globals())
body = textwrap.dedent(body)
for itval in [1, 2, 3]:
    it = itval
    ITERS = 999
    exec(body, globals())
    print(f"[dbg6] AFTER it{itval} val={val_expected():.4f} trial0_back={trial0_back()}", flush=True)
print("[dbg6] done", flush=True)
