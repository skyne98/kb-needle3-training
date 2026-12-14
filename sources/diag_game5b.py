import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game5.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
e = make_env(random.Random(910000), 5, False, False, 0)
print("trial0 env pos", e.pos, "heading", e.heading, "goal", e.goal, "ctx", e.ctx(), flush=True)
for wi in range(4):
    c = e.clone()
    d0 = e.dist_to_goal()
    ev = c.step_word(RELS[wi])
    d1 = 0 if c.done else c.dist_to_goal()
    print(f"action {RELS[wi]} ev={ev} reward={reward_of(d0, d1, ev, c.done):.3f} newpos={c.pos}", flush=True)
for name, path in [("stageA", "/tmp/bottest/rl_game1_sft.pt"), ("game5it10", "/tmp/bottest/rl_game5_last.pt")]:
    load_state(path)
    p = word_probs([e.ctx()])[0]
    print(name, "probs", [round(float(x), 3) for x in p], "argmax", RELS[int(torch.argmax(p))], flush=True)
i = src.find("pool.append")
print("--- pool code ---", flush=True)
print(src[i-700:i+200], flush=True)
