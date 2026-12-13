
import subprocess, time, re, os, sys, statistics
n,bs,ep=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
env=dict(os.environ, CACTUS_TELEMETRY="0", JAX_COMPILATION_CACHE_DIR="/tmp/jaxcache")
cmd=["/tmp/gpts3venv/bin/cactus","finetune",f"/tmp/bottest/data{n}.jsonl","--epochs",str(ep),"--batch-size",str(bs),"--val-split","0","--out","/tmp/bottest/bench_adapter.safetensors"]
t0=time.time(); steps=[]
p=subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
for line in p.stdout:
    m=re.search(r"step\s+(\d+)/(\d+)", line)
    if m: steps.append((int(m.group(1)), time.time()-t0))
    if m and m.group(1) and int(m.group(1))%16==0: print(f"[{time.time()-t0:7.1f}s] {line.rstrip()}", flush=True)
rc=p.wait()
print(f"rc={rc} total_wall={time.time()-t0:.1f}s steps={len(steps)} first_step_at={steps[0][1]:.1f}s" if steps else f"rc={rc} no steps", flush=True)
if len(steps)>20:
    core=steps[10:-5]
    (s1,t1),(s2,t2)=core[0],core[-1]
    steady=(t2-t1)/(s2-s1)
    intervals=[core[i+1][1]-core[i][1] for i in range(len(core)-1)]
    print(f"STEADY core steps {s1}->{s2}: mean {steady:.4f}s/step median {statistics.median(intervals):.4f}s/step = {bs/steady:.1f} ex/s ; {(bs*256)/steady:.0f} tok/s padded(seq256)", flush=True)
