import sys, random, torch, os
sys.argv = ["x", "1", "0.0001"]
src = open("/tmp/bottest/rl_game2.py").read()
head = src.split("# ----- Stage A")[0]
g = {"__name__": "__diag__"}
exec(compile(head, "rl_game2_head", "exec"), g)
model = g["model"]; tok = g["tok"]; RELS = g["RELS"]
word_probs = g["word_probs"]; make_env = g["make_env"]; make_train_env = g["make_train_env"]
ckpt = os.environ.get("CKPT", "/tmp/bottest/rl_game2_last.pt")
sd = torch.load(ckpt, map_location="cuda")
with torch.no_grad():
    model.head.data.copy_(sd["head"])
    for i, L in enumerate(model.layers):
        L["w_qkv"].data.copy_(sd[f"L{i}.w_qkv"]); L["w_gate"].data.copy_(sd[f"L{i}.w_gate"]); L["out_proj"].data.copy_(sd[f"L{i}.out_proj"])
def rollout(envs, mode, cap=400):
    envs = [e.clone() for e in envs]
    rng = random.Random(1234)
    steps_used = []
    for st in range(cap):
        act = [e for e in envs if not e.done]
        if not act: break
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            if mode == "greedy":
                wi = int(torch.argmax(probs[j]))
            else:
                wi = int(torch.multinomial(probs[j], 1).item())
            e.step_word(RELS[wi])
    succ = sum(1 for e in envs if e.done)
    falls = sum(e.falls for e in envs); keys = sum(e.keys_got for e in envs); ports = sum(e.portal_uses for e in envs)
    return succ, falls, keys, ports
def suite(n, seed0, cnt=16, key=False, portal=False, nhaz=0):
    out = []; s = seed0
    while len(out) < cnt:
        rng = random.Random(s); s += 613
        e = make_env(rng, n, key, portal, nhaz)
        if e is not None: out.append(e)
    return out
suites = {
    "plain5": suite(5, 310000),
    "plain7": suite(7, 320000),
    "plain9": suite(9, 330000),
    "plain11": suite(11, 315000),
    "key9": suite(9, 350000, key=True),
    "hazard9": suite(9, 360000, nhaz=3),
}
for name, envs in suites.items():
    for mode in ("greedy", "sampled"):
        succ, falls, keys, ports = rollout(envs, mode)
        print(f"{name} {mode}: succ {succ}/{len(envs)} falls={falls} keys={keys} portals={ports}", flush=True)
print("DIAG_DONE", flush=True)
