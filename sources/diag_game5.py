import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game5.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
load_state(os.environ.get("CKPT", "/tmp/bottest/rl_game5_last.pt"))
print("[diag] loaded checkpoint", flush=True)
for trial in range(3):
    e = make_env(random.Random(910000 + trial * 37), 5, False, False, 0)
    print(f"=== trial {trial} goal={e.goal} start={e.pos} heading={e.heading}", flush=True)
    seen = {}
    looped = False
    for step in range(80):
        ctx = e.ctx()
        probs = word_probs([ctx])[0]
        wi = int(torch.argmax(probs))
        key = (e.pos, e.heading)
        print(f"s{step} pos={e.pos} h={e.heading} ctx={ctx} p={[round(float(x), 2) for x in probs]} -> {RELS[wi]}", flush=True)
        e.step_word(RELS[wi])
        if e.done:
            print("DONE", flush=True); break
        if key in seen and not looped:
            print(f"FIRST repeat of (pos,heading) from step {seen[key]}", flush=True); looped = True
        seen[key] = step
    try:
        for y in range(e.n):
            row = ""
            for x in range(e.n):
                c = "#" if (x, y) in e.walls else ("." if (x, y) not in e.visited else "o")
                if (x, y) == e.goal: c = "G"
                if (x, y) == e.pos: c = "@" if not e.done else "*"
                row += c
            print(row, flush=True)
        print("visited count", len(e.visited), flush=True)
    except Exception as ex:
        print("map fail", ex, flush=True)
def sampled_eval(n, seed0):
    envs = []; s = seed0
    while len(envs) < 16:
        e = make_env(random.Random(s), n, False, False, 0); s += 977
        if e is not None: envs.append(e)
    for step in range(300):
        act = [e for e in envs if not e.done]
        if not act: break
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            e.step_word(RELS[int(torch.multinomial(probs[j], 1))])
    return sum(1 for e in envs if e.done)
print("sampled plain5", sampled_eval(5, 920000), "/16 plain9", sampled_eval(9, 930000), "/16", flush=True)
