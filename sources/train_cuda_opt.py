
import sys, json, time, torch, torch.nn.functional as F
sys.path.insert(0, "/tmp/needle3-cuda")
from needle_cuda.locate import find_cact
from needle_cuda.cact import read_cact, unpack_named
from needle_cuda.model import NeedleModel
from needle_cuda.tokenizer import CactTokenizer
import needle_cuda.prompt as prompt

mode = sys.argv[1] if len(sys.argv)>1 else "base"
bs = int(sys.argv[2]) if len(sys.argv)>2 else 8
steps = int(sys.argv[3]) if len(sys.argv)>3 else 8
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

path = find_cact(); g, ts = read_cact(path); W = unpack_named(g, ts)
tok = CactTokenizer(W["tokenizer_blob"])
model = NeedleModel(g, W, device="cuda", dtype=torch.bfloat16, quant=False, kv_quant=False, q_quant=False, mlp_quant=False)

def cast_all(m, dt):
    def cv(t):
        return t.to(dt) if isinstance(t, torch.Tensor) and t.is_floating_point() else t
    m.embedding = cv(m.embedding); m.head = cv(m.head); m.final_norm = cv(m.final_norm)
    m.phi = cv(m.phi); m.p1 = cv(m.p1); m.p2 = cv(m.p2)
    for Lw in m.layers:
        for k in list(Lw):
            if isinstance(Lw[k], torch.Tensor): Lw[k] = cv(Lw[k])
    for s in m.engrams.values():
        for k in list(s):
            if isinstance(s[k], torch.Tensor): s[k] = cv(s[k])

if "bf16" in mode: cast_all(model, torch.bfloat16)

params=[]
for Lw in model.layers:
    for k in ("w_qkv","w_gate","out_proj"):
        Lw[k].requires_grad_(True); params.append(Lw[k])
model.head.requires_grad_(True); params.append(model.head)
opt=torch.optim.AdamW(params, lr=1e-4)

rows=[json.loads(l) for l in open("/tmp/bottest/data4096.jsonl")][:bs*2]
seqs=[]; labs=[]
for r in rows:
    p = prompt.render("", json.dumps(r["tools"]), r["query"])
    a = "<think>\n\n</think>\n<tool_call>" + json.dumps(r["answers"], separators=(",",":")) + "</tool_call><|im_end|>" if r["answers"] else "<think>\n\n</think>\n<|im_end|>"
    pids=tok.encode(p); aids=tok.encode(a)
    seqs.append(pids+aids); labs.append([-100]*len(pids)+aids)
T=max(len(s) for s in seqs)
ids=torch.full((bs,T),0,dtype=torch.long); lb=torch.full((bs,T),-100,dtype=torch.long)
for i in range(bs):
    ids[i,:len(seqs[i])]=torch.tensor(seqs[i]); lb[i,:len(seqs[i])]=torch.tensor(labs[i])
ids=ids.cuda(); lb=lb.cuda()
print(f"mode={mode} bs={bs} seqlen={T} tokens/step={bs*T}", flush=True)

fwd = model.forward
if "compile" in mode:
    fwd = torch.compile(model.forward, dynamic=False)
def run(ids):
    if "ckpt" in mode:
        return torch.utils.checkpoint.checkpoint(lambda x: model.forward(x)[0], ids, use_reentrant=False)
    lg,_ = fwd(ids); return lg

t_all=time.time()
for step in range(steps):
    t0=time.time(); torch.cuda.synchronize()
    logits=run(ids)
    loss=F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]).float(), lb[:,1:].reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); torch.cuda.synchronize()
    dt=time.time()-t0
    print(f"step {step} loss {loss.item():.4f} {dt:.3f}s {bs*T/dt:.0f} tok/s mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
print("DONE", flush=True)
