import re
s = open('/tmp/bottest/rl_game1.py').read()
def rep(old, new):
    global s
    c = s.count(old)
    print('count', c, '::', old[:60].replace(chr(10), ' '))
    if c != 1:
        raise SystemExit('ABORT count %d' % c)
    s = s.replace(old, new)
rep('elif ev == "bump": r -= 0.05', 'elif ev == "bump": r -= 0.4')
rep('def reward_of(d0, d1, ev, done):\n    r = 0.0', 'def reward_of(d0, d1, ev, done):\n    r = -0.02')
rep('''    if git < 25: n = rng.choice([9,11,13,15])
    elif git < 60: n = rng.choice([13,15,17,19,21])
    else: n = rng.choice([17,19,21,23,25,27])
    with_key = rng.random() < 0.35
    with_portal = rng.random() < 0.30
    n_haz = rng.choice([0,0,2,4,6])''',
'''    if git < 30:
        n = rng.choice([5,7])
        with_key = False; with_portal = False; n_haz = 0
    elif git < 60:
        n = rng.choice([7,9,11])
        with_key = False; with_portal = False; n_haz = 0
    elif git < 90:
        n = rng.choice([11,13])
        with_key = rng.random() < 0.3; with_portal = rng.random() < 0.3; n_haz = rng.choice([0,0,2])
    else:
        n = rng.choice([13,15,17])
        with_key = rng.random() < 0.35; with_portal = rng.random() < 0.3; n_haz = rng.choice([0,0,2,4,6])''')
rep('for step in range(150):', 'for step in range(200):')
rep('for _ in range(8)]', 'for _ in range(12)]')
rep('NST = 72', 'NST = 128')
for a, b in [('rl_game1_last','rl_game5_last'),('rl_game1_best','rl_game5_best'),('rl_game1_trained','rl_game5_trained'),('rl_game1_sft','rl_game5_sft')]:
    print('paths', a, s.count(a)); s = s.replace(a, b)
geval = '''def greedy_eval(n, with_key, with_portal, n_haz, seed0, cnt=16):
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
best = run_eval("stageA")'''
rep('best = run_eval("stageA")', geval)
rep('''    if it % 5 == 0 or it == ITERS:
        tot = run_eval(f"it{it}")''',
'''    if it % 10 == 0 or it == ITERS:
        print(f"[geval] plain9 {greedy_eval(9, False, False, 0, 820000+it)} plain5 {greedy_eval(5, False, False, 0, 830000+it)}", flush=True)
        tot = run_eval(f"it{it}")''')
m = re.search(r'BETA = [0-9.]+', s)
print('BETA line:', m.group(0) if m else 'none')
mm = re.search(r'NST = \d+', s)
print('NST line:', mm.group(0) if mm else 'none')
open('/tmp/bottest/rl_game5.py', 'w').write(s)
print('written rl_game5.py')
