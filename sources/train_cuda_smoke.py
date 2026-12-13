
import sys, json, time, torch, torch.nn.functional as F
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt
import needle_cuda.tokenizer as tokmod

path = find_cact(); print("cact:", path, flush=True)
g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
print("tok attrs:", [a for a in dir(tok) if not a.startswith("_")], flush=True)
PAD = getattr(tokmod, "PAD_ID", 0)
print("PAD_ID:", PAD, "BOS probe:", tok.encode("hello")[:5], flush=True)

model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)
print("model built; layers:", len(model.layers), flush=True)

def make_batch(n):
    rows=[]
    with open("/tmp/bottest/data4096.jsonl") as f:
        for line in f:
            if len(rows)>=n: break
            rows.append(json.loads(line))
    seqs=[]; labs=[]
    for r in rows:
        p = prompt.render("", json.dumps(r["tools"]), r["query"])
        if r["answers"]:
            a = "<think>\n\n</think>\n<tool_call>" + json.dumps(r["answers"], separators=(",",":")) + "</tool_call><|im_end|>"
        else:
            a = "<think>\n\n</think>\n<|im_end|>"
        pids = tok.encode(p); aids = tok.encode(a)
        seq = pids + aids
        lab = [-100]*len(pids) + aids
        seqs.append(seq); labs.append(lab)
    T=max(len(s) for s in seqs)
    ids=torch.full((len(seqs),T), PAD, dtype=torch.long)
    lb=torch.full((len(seqs),T), -100, dtype=torch.long)
    for i,(s,l) in enumerate(zip(seqs,labs)):
        ids[i,:len(s)]=torch.tensor(s); lb[i,:len(l)]=torch.tensor(l)
    return ids.cuda(), lb.cuda()

# trainable: layer projection weights + head (full-FT smoke)
params=[]
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"):
        t=Lw[k]; t.requires_grad_(True); params.append(t)
model.head.requires_grad_(True); params.append(model.head)
opt=torch.optim.AdamW(params, lr=1e-4)
print("trainable tensors:", len(params), flush=True)

for bs, steps in [(4,10),(8,8)]:
    ids, lb = make_batch(bs*3)  # rotating-ish batches from same head of file
    print(f"\n=== bs={bs} seqlen={ids.shape[1]} ===", flush=True)
    for step in range(steps):
        t0=time.time()
        logits,_ = model.forward(ids)
        loss=F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]).float(), lb[:,1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        ntok = ids.shape[0]*ids.shape[1]
        print(f"step {step} loss {loss.item():.4f} {time.time()-t0:.3f}s {ntok/(time.time()-t0):.0f} tok/s", flush=True)
    del ids, lb
print("DONE", flush=True)
