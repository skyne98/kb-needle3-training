import sys, os
sys.argv = ["x", "1", "0.0001"]
src = open('/tmp/bottest/rl_game5.py').read()
head = src.split("# ----- Stage A")[0]
exec(head, globals())
e = make_env(random.Random(910000), 5, False, False, 0)
ctx = e.ctx()
print("ctx", ctx, flush=True)
for name, path in [("stageA", "/tmp/bottest/rl_game1_sft.pt"), ("game5it10", "/tmp/bottest/rl_game5_last.pt")]:
    load_state(path)
    with torch.no_grad():
        pc = word_probs([ctx] * 32)[0]
        seq = prompt_ids(query_ctx(ctx)) + COMP_PREFIX
        ids = torch.full((32, T_FIXED), tok.pad_id, dtype=torch.long)
        for i in range(32): ids[i, :len(seq)] = torch.tensor(seq)
        le, _ = model.forward(ids.cuda())
        pe = torch.softmax(le[0, len(seq)-1, CAND_IDS_T].float(), dim=-1)
        lc, _ = compiled(ids.cuda())
        pc2 = torch.softmax(lc[0, len(seq)-1, CAND_IDS_T].float(), dim=-1)
    print(name, "compiled", [round(float(x),3) for x in pc], "eager", [round(float(x),3) for x in pe], "compiled2", [round(float(x),3) for x in pc2], flush=True)
    print(name, "logit gap max", float((lc[0, len(seq)-1].float() - le[0, len(seq)-1].float()).abs().max()), flush=True)
# gradient direction unit test in eager space
load_state("/tmp/bottest/rl_game1_sft.pt")
opt = torch.optim.AdamW(PARAMS, lr=3e-4)
seq = prompt_ids(query_ctx(ctx)) + COMP_PREFIX
ids = torch.full((32, T_FIXED), tok.pad_id, dtype=torch.long)
for i in range(32): ids[i, :len(seq)] = torch.tensor(seq)
R = torch.tensor([[0.28, 0.28, -0.42, -0.42]] * 8, dtype=torch.float32)
A = (R - R.mean(dim=1, keepdim=True)) / (R.std(dim=1, keepdim=True, unbiased=True) + 1e-4)
words_t = torch.tensor([[0,1,2,3]] * 8, dtype=torch.long)
logits, _ = model.forward(ids.cuda())
cand = logits[:, :, CAND_IDS_T]
lp_all = torch.log_softmax(cand.float(), dim=-1)
rows = torch.arange(32, device="cuda")
pick = lp_all[rows, len(seq)-1, words_t.reshape(-1).cuda()]
surr = (pick.reshape(8,4) * A.cuda()).mean()
loss = -surr
loss.backward()
gn = torch.nn.utils.clip_grad_norm_(PARAMS, 1.0)
opt.step()
with torch.no_grad():
    le2, _ = model.forward(ids.cuda())
    pe2 = torch.softmax(le2[0, len(seq)-1, CAND_IDS_T].float(), dim=-1)
    lc2, _ = compiled(ids.cuda())
    pc3 = torch.softmax(lc2[0, len(seq)-1, CAND_IDS_T].float(), dim=-1)
print("after 1 eager step: eager", [round(float(x),3) for x in pe2], "compiled", [round(float(x),3) for x in pc3], "gn", float(gn), flush=True)
