import re
s = open('/tmp/bottest/rl_game5.py').read()
def rep(old, new):
    global s
    c = s.count(old)
    print('count', c, '::', old[:60].replace(chr(10), ' '))
    if c != 1:
        raise SystemExit('ABORT count %d' % c)
    s = s.replace(old, new)
m = re.search(r'G = 16', s)
print('G16 found:', bool(m))
rep('G = 16', 'G = 4')
rep('CH = 2  # states per microbatch chunk (32 rows, same shape as SFT graph)', 'CH = 16  # states per microbatch chunk (64 rows with G=4)')
rep('NST = 128', 'NST = 192')
for a, b in [('rl_game5_last','rl_game7_last'),('rl_game5_best','rl_game7_best'),('rl_game5_trained','rl_game7_trained'),('rl_game5_sft','rl_game7_sft')]:
    print('paths', a, s.count(a)); s = s.replace(a, b)
rep('''    envs = [make_train_env(master, it) for _ in range(12)]
    pool = []
    for step in range(200):
        act = [e for e in envs if not e.done]
        if not act: break
        for e in act: pool.append(e.clone())
        probs = word_probs([e.ctx() for e in act])
        for j, e in enumerate(act):
            w = RELS[torch.multinomial(probs[j], 1).item()]
            e.step_word(w)''',
'''    envs = [make_train_env(master, it) for _ in range(12)]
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
            e.step_word(w)''')
rep('        ws = torch.multinomial(probs_old[i], G, replacement=True).tolist()',
    '        ws = [0, 1, 2, 3]')
rep('''    if git < 30:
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
        with_key = rng.random() < 0.35; with_portal = rng.random() < 0.3; n_haz = rng.choice([0,0,2,4,6])''',
'''    if git < 50:
        n = rng.choice([5,7])
        with_key = False; with_portal = False; n_haz = 0
    elif git < 90:
        n = rng.choice([7,9,11])
        with_key = False; with_portal = False; n_haz = 0
    else:
        n = rng.choice([11,13,15])
        with_key = rng.random() < 0.3; with_portal = rng.random() < 0.3; n_haz = rng.choice([0,0,2,4])''')
open('/tmp/bottest/rl_game7.py', 'w').write(s)
print('written rl_game7.py')
