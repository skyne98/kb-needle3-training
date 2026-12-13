import random, time, sys
import numpy as np

DIRS = [(-1,0),(0,1),(1,0),(0,-1)]  # U R D L clockwise
REL = ["right","forward","left","back"]  # relative in priority order

def make_randwall(n, pwall, seed):
    rng = np.random.default_rng(seed)
    wall = rng.random((n,n)) < pwall
    wall[0,:]=wall[-1,:]=True; wall[:,0]=wall[:,-1]=True
    wall[1,1]=False; wall[n-2,n-2]=False
    return wall

def make_cellmaze(C, loop_q, seed):
    # char grid (2C+1)x(2C+1); cells at odd coords
    rng = random.Random(seed)
    n = 2*C+1
    wall = np.ones((n,n), dtype=bool)
    seen = [[False]*C for _ in range(C)]
    stack=[(0,0)]; seen[0][0]=True; wall[1,1]=False
    while stack:
        r,c = stack[-1]
        nbrs=[]
        for k,(dr,dc) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]):
            nr,nc=r+dr,c+dc
            if 0<=nr<C and 0<=nc<C and not seen[nr][nc]: nbrs.append((nr,nc,dr,dc))
        if not nbrs: stack.pop(); continue
        nr,nc,dr,dc = rng.choice(nbrs)
        wall[1+2*r+dr, 1+2*c+dc]=False
        wall[1+2*nr,1+2*nc]=False
        seen[nr][nc]=True; stack.append((nr,nc))
    # add loops: remove some removable walls between cells
    if loop_q>0:
        for r in range(1,n-1):
            for c in range(1,n-1):
                if wall[r,c]:
                    horiz = wall[r,c-1]==False and wall[r,c+1]==False and r%2==1
                    vert = wall[r-1,c]==False and wall[r+1,c]==False and c%2==1
                    if (horiz or vert) and rng.random()<loop_q:
                        wall[r,c]=False
    return wall

def run_oracle(wall, start, goal, cap=3_000_000, variant="aligned"):
    n = wall.shape[0]
    flat_wall = wall.ravel()
    visited = bytearray(n*n)
    parent = np.full(n*n, -1, dtype=np.int32)
    pos = start[0]*n+start[1]; gidx = goal[0]*n+goal[1]
    visited[pos]=1
    heading = 1  # R
    steps=0; bumps=0
    t0=time.time()
    while steps<cap:
        r,c = divmod(pos,n)
        gr,gc = goal
        hv = DIRS[heading]; rv = DIRS[(heading+1)%4]
        f = (gr-r)*hv[0] + (gc-c)*hv[1]
        s = (gr-r)*rv[0] + (gc-c)*rv[1]
        # neighbour states in relative order right,forward,left,back
        states=[]
        for rel in range(4):
            d = (heading + [1,0,3,2][rel]) % 4
            dr,dc = DIRS[d]; nr,nc=r+dr,c+dc
            if not (0<=nr<n and 0<=nc<n) or flat_wall[nr*n+nc]:
                states.append("#"); continue
            nidx=nr*n+nc
            if nidx==gidx: states.append("G")
            elif parent[pos]==nidx: states.append("*")
            elif visited[nidx]: states.append("o")
            else: states.append(".")
        aligned=set()
        if f>0: aligned.add(1)
        if f<0: aligned.add(3)
        if s>0: aligned.add(0)
        if s<0: aligned.add(2)
        order = [0,1,2,3]
        chosen=None
        if "G" in states: chosen=states.index("G")
        else:
            if variant=="aligned":
                cand=[rel for rel in order if states[rel]=="." and rel in aligned]
                if not cand: cand=[rel for rel in order if states[rel]=="."]
            elif variant=="dominant":
                pref=[]
                if abs(f)>=abs(s) and f!=0: pref.append(1 if f>0 else 3)
                if s!=0: pref.append(0 if s>0 else 2)
                if abs(s)>abs(f) and s!=0: pref[0],pref[-1]=pref[0],pref[-1]
                pref += [x for x in order if x not in pref]
                cand=[rel for rel in pref if states[rel]=="."]
            if cand: chosen=cand[0]
            elif "*" in states: chosen=states.index("*")
            elif "o" in states: chosen=states.index("o")
            else: return ("stuck-no-move", steps, time.time()-t0)
        if chosen is None: return ("none",steps,time.time()-t0)
        d = (heading + [1,0,3,2][chosen]) % 4
        dr,dc=DIRS[d]; nr,nc=r+dr,c+dc
        if not (0<=nr<n and 0<=nc<n) or flat_wall[nr*n+nc]:
            bumps+=1; return ("bump",steps,time.time()-t0)
        nidx=nr*n+nc
        if not visited[nidx]:
            visited[nidx]=1; parent[nidx]=pos
        pos=nidx; heading=d; steps+=1
        if pos==gidx: return ("reached",steps,time.time()-t0)
    return ("cap",steps,time.time()-t0)

if __name__=="__main__":
    tests=[]
    for n,p in [(100,0.22),(200,0.22),(200,0.30)]:
        tests.append((f"randwall{n} p{p}", make_randwall(n,p,42), (1,1),(n-2,n-2)))
    for C,q in [(50,0.1),(100,0.1),(100,0.25)]:
        w=make_cellmaze(C,q,7); n=w.shape[0]
        tests.append((f"cellmaze C{C} loop{q} grid{n}", w, (1,1),(n-2,n-2)))
    for name,w,s,g in tests:
        for var in ["aligned","dominant"]:
            res,steps,dt = run_oracle(w,s,g,cap=2_000_000,variant=var)
            print(f"{name} {var}: {res} steps={steps} simtime={dt:.1f}s", flush=True)
