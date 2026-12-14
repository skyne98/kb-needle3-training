import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game10.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
CKPT = os.environ.get("CKPT", "/tmp/bottest/rl_game10_best.pt")
load_state(CKPT)
print("[diag10] loaded", CKPT, flush=True)
def run_suite(label, n, wk, wp, nh, ws, cnt=32, seed0=555000, greedy=True):
    envs = []; s = seed0
    while len(envs) < cnt:
        e = make_env(random.Random(s), n, wk, wp, nh, ws); s += 131
        if e is not None: envs.append(e)
    cap = 30 * n
    for step in range(cap):
        act = [e for e in envs if not e.done]
        if not act: break
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            wi = int(torch.argmax(probs[j])) if greedy else int(torch.multinomial(probs[j], 1))
            e.step_word(RELS[wi])
    done = sum(1 for e in envs if e.done)
    print(f"[diag10] {label}: done {done}/{cnt} keys={sum(e.keys_got for e in envs)} portals={sum(e.portal_uses for e in envs)} falls={sum(e.falls for e in envs)} switches={sum(e.switches_pressed for e in envs)} {'greedy' if greedy else 'sampled'}", flush=True)
    return done
run_suite("plain13(regression)", 13, False, False, 0, False, seed0=555000)
run_suite("switch13(NOVEL)", 13, False, False, 0, True, seed0=556000)
run_suite("switch21(NOVEL)", 21, False, False, 0, True, seed0=557000)
run_suite("switchkey13(NOVEL-COMBO)", 13, True, False, 0, True, seed0=558000)
run_suite("switch13(NOVEL)", 13, False, False, 0, True, seed0=559000, greedy=False)
