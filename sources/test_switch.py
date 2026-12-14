import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game10.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
print("head loaded")
def face(e, frm, to):
    d = (to[0]-frm[0], to[1]-frm[1])
    e.pos = frm; e.heading = DIRS.index(d)
ok = 0
for s in range(200):
    e = make_env(random.Random(31000+s*17), 13, False, False, 0, True)
    if e is None or e.switch_cell is None: continue
    assert e.dist_to_goal() < 10**8, "unsolvable switch env"
    gate = next(iter(e.gates))
    assert e.sensor_char(gate) == "T"
    # bump closed gate
    nb = None
    for dr, dc in DIRS:
        cand = (gate[0]+dr, gate[1]+dc)
        if not e.wall[cand] and cand != e.switch_cell: nb = cand; break
    assert nb is not None
    e2 = e.clone(); face(e2, nb, gate); ev = e2.step_word("forward")
    assert ev == "bump" and e2.pos == nb, ev
    # press switch
    snb = None
    for dr, dc in DIRS:
        cand = (e.switch_cell[0]+dr, e.switch_cell[1]+dc)
        if not e.wall[cand] and cand not in e.gates: snb = cand; break
    assert snb is not None
    face(e2, snb, e.switch_cell); ev = e2.step_word("forward")
    assert e2.switch_on and e2.switches_pressed == 1 and ev == "switch", ev
    assert not e.switch_on, "clone leaked"
    # now gate passable
    face(e2, nb, gate); ev = e2.step_word("forward")
    assert e2.pos == gate, (ev, e2.pos, gate)
    ok += 1
print("switch envs OK:", ok)
# random walk smoke on mixed switch envs
done = 0
for s in range(16):
    e = make_env(random.Random(61000+s*31), 21, True, True, 4, True)
    assert e is not None and e.switch_cell is not None
    for _ in range(600):
        if e.done: break
        e.step_word(random.choice(RELS))
    done += 1 if e.done else 0
print("random-walk smoke done:", done, "/16 (random baseline, not a target)")
print("ALL OK")
