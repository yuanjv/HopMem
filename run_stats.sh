#!/usr/bin/env bash
# run_stats.sh -- collect every number the final report needs, in order.
# Run from the repo root:  bash run_stats.sh
set -u
cd "$(dirname "$0")"
LOG="stats_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

hr() { printf '\n\n==================== %s ====================\n\n' "$1"; }

# ---------------------------------------------------------------- PHASE 0
hr "PHASE 0: selftest (expect 'all 47 passed')"
python hopmem.py selftest

# ---------------------------------------------------------------- PHASE 1
hr "PHASE 1: applied demo (SPEC 19.5)"
python hopmem_demo.py --verbose

# ---------------------------------------------------------------- PHASE 2
hr "PHASE 2: note-taker retention sweep -> Table 3.4"
rm -f wk_*.pt
for C in 4 8 12 16; do for IMP in uniform novelty; do for DT in 0 1; do
  python hopmem_notes.py add --file week.md --lines --C "$C" \
         --importance "$IMP" --dt "$DT" --db "wk_${C}_${IMP}_${DT}.pt"
done; done; done

cat > tab34.py <<'PY'
import torch, random
FAM = ["lease","budget","alice","api","decision","vendor","standup","backup",
       "lease","roadmap","staging","alice","api","acme","standup","conference",
       "lease","staging","vendor","backup","roadmap","alice","api","standup",
       "lease","conference","staging","acme","backup","standup","roadmap","vendor",
       "lease","lease","api","standup","backup","roadmap","alice","acme"]
n=len(FAM); cnt={f:FAM.count(f) for f in set(FAM)}; order=sorted(cnt,key=lambda f:-cnt[f])
def sc(k):
    fs={FAM[i] for i in k}
    return len(fs), sum(1 for i in range(n) if FAM[i] in fs)/n
print(f"{'method':32s}"+"".join(f"C={c:<10d}" for c in (4,8,12,16)))
for imp in ("novelty","uniform"):
    for dt in (1,0):
        row=[]
        for C in (4,8,12,16):
            ck=torch.load(f"wk_{C}_{imp}_{dt}.pt",map_location="cpu",weights_only=False)
            k=set()
            for a in ck["atoms"]: k|=set(a["prov"])
            f_,c_=sc(k); row.append(f"{f_}/ {c_:.2f}")
        print(f"HopMem {imp:8s} dt={dt}        "+"".join(f"{x:<12s}" for x in row))
fifo,rnd,ora=[],[],[]
for C in (4,8,12,16):
    f_,c_=sc(set(range(n-C,n))); fifo.append(f"{f_}/ {c_:.2f}")
    random.seed(0); fs,cs=[],[]
    for _ in range(200):
        a,b=sc(set(random.sample(range(n),C))); fs.append(a); cs.append(b)
    rnd.append(f"{sum(fs)/200:.1f}/ {sum(cs)/200:.2f}")
    ora.append(f"{len(order[:C])}/ {sum(cnt[f] for f in order[:C])/n:.2f}")
for nm,row in (("FIFO (last C)",fifo),("Random-C (200 draws)",rnd),("Oracle families",ora)):
    print(f"{nm:32s}"+"".join(f"{x:<12s}" for x in row))
PY
python tab34.py

# ---------------------------------------------------------------- PHASE 3
hr "PHASE 3: note-taker QA + beta/kappa -> Tables 3.5 and 3.6"
cat > exp_notes.py <<'PY'
import math, torch, torch.nn.functional as F
import hopmem as H, hopmem_notes as N
from sentence_transformers import SentenceTransformer
FAM = ["lease","budget","alice","api","decision","vendor","standup","backup",
       "lease","roadmap","staging","alice","api","acme","standup","conference",
       "lease","staging","vendor","backup","roadmap","alice","api","standup",
       "lease","conference","staging","acme","backup","standup","roadmap","vendor",
       "lease","lease","api","standup","backup","roadmap","alice","acme"]
notes=N.note_lines(open("week.md",encoding="utf-8").read(),3); assert len(notes)==40,len(notes)
Z=torch.from_numpy(SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    .encode(notes,batch_size=64,normalize_embeddings=True,convert_to_numpy=True)).double()
def mk(b=None,keep=False):
    bb=b if b is not None else N.BETA_REF
    kk=N.KAPPA_REF if (keep or b is None) else N.rescale_kappa(bb,0.01047,0.00068,0.6703)
    p=H.Params(omega=0.01047,Gamma=0.1811,eps_bar=0.00068,beta=bb,kappa=kk,dtype=torch.float64)
    for q in p.parameters(): q.requires_grad_(False)
    return p,0.6703
def stream(C,imp,dt,p,tau,skip=None,drop=None):
    m=H.HopMem(p,Z.shape[1],C=C,tau=tau,dtype=torch.float64,policy="resfirst"); pr=[]
    for i in range(40):
        if i==skip or (drop is not None and FAM[i]==drop): continue
        z=F.normalize(Z[i],dim=-1); s=1.0 if imp=="uniform" else N.novelty(pr,z)
        m.write(z,s,m.t+dt,prov=i); pr.append(z)
    return m
def kept(m):
    o=set()
    for a in m.atoms: o|=set(a["prov"])
    return o
def ask(m,i,p,tau,dt):
    m._advance(m.t+max(dt,1e-9))
    if not m.atoms: return False,None
    Zs,la=m.Zs[None],m.log_alpha[None]; q=F.normalize(Z[i],dim=-1)[None]
    lg=H.gibbs_logits(Zs,la,q,p); K=Zs.shape[1]
    if float((lg[0,:K]-lg[0,K]).max())<=math.log(tau): return False,None
    u=H.read(Zs,la,q,p,20)[0]
    return True,set(m.atoms[int((m.Zs@u).argmax())]["prov"])
p0,t0=mk()
print("=== Table 3.5  leave-one-note-out, 40 cues ===")
for imp,dt in (("novelty",1),("uniform",1),("uniform",0)):
    for C in (8,12,16):
        ok=wr=hal=un=0; rec=[]
        for i in range(40):
            m=stream(C,imp,dt,p0,t0,skip=i); k=kept(m)
            ans=any(FAM[j]==FAM[i] for j in k); cm,pr=ask(m,i,p0,t0,dt)
            if not ans: un+=1; hal+=int(cm)
            elif cm:
                if pr and any(FAM[j]==FAM[i] for j in pr): ok+=1
                else: wr+=1
            kk=[j for j in range(40) if j!=i][-C:]
            cs=Z[kk]@F.normalize(Z[i],dim=-1)
            fans=any(FAM[j]==FAM[i] for j in kk)
            rec.append((float(cs.max()),FAM[kk[int(cs.argmax())]],fans,FAM[i]))
        best=None
        for th in [g/100 for g in range(101)]:
            c_=h_=0
            for mx,f_,an,cf in rec:
                if mx>th:
                    if an and f_==cf: c_+=1
                    elif not an: h_+=1
            if best is None or (c_-h_)>best[0]: best=(c_-h_,th,c_,h_)
        print(f"HopMem {imp:8s} dt={dt} C={C:<3d} correct {ok:2d} wrong-fam {wr} halluc {hal}/{un}"
              f"   | FIFO+tuned th={best[1]:.2f} correct {best[2]:2d} halluc {best[3]}")
print()
print("=== Table 3.6  beta/kappa, C=8 uniform dt=0, 40 off-topic cues ===")
for b in (20.70,16,12,8,6):
    for keep in ((True,) if b==20.70 else (True,False)):
        p,t=mk(b,keep); m=stream(8,"uniform",0,p,t)
        fams=len({FAM[i] for i in kept(m)}); fc=tot=0
        for f in sorted(set(FAM)):
            m2=stream(8,"uniform",0,p,t,drop=f)
            for i in [j for j in range(40) if FAM[j]==f]:
                cm,_=ask(m2,i,p,t,0); fc+=int(cm); tot+=1
        print(f"beta {b:5.2f} kappa {float(p.kappa):7.2f} {'keep' if keep else 'rescaled':9s}"
              f" merges {m.n_fuse:2d} families {fams:2d} real-cue false {fc}/{tot}")
PY
python exp_notes.py

# ---------------------------------------------------------------- PHASE 4
hr "PHASE 4: LM copy task (causal x2, legacy x2, uncompressed)"
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --seed 0
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --seed 1
python hopmem_lm_train.py --ckpt refit.pt        --task copy --train_steps 200 --legacy_center --seed 0
python hopmem_lm_train.py --ckpt refit.pt        --task copy --train_steps 200 --legacy_center --seed 1
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --C 128 --seed 0

# ---------------------------------------------------------------- PHASE 5
hr "PHASE 5: LM real text (novel1 sweep + novel2 replicate)"
python - <<'PY'
import os
from datasets import load_dataset
need = [f for f in ("novel.txt","novel2.txt") if not (os.path.exists(f) and os.path.getsize(f) >= 200000)]
if need:
    ds = load_dataset('sedthh/gutenberg_english', split='train')
    col = next(k for k in ds.column_names if k.lower()=='text')
    for start, out in [(0,'novel.txt'),(500,'novel2.txt')]:
        if out not in need: continue
        parts, total = [], 0
        for i in range(start, len(ds)):
            t = ds[i][col]
            if not isinstance(t,str) or len(t) < 5000: continue
            parts.append(t); total += len(t)
            if total >= 250000: break
        open(out,'w',encoding='utf-8').write("\n\n".join(parts))
        print(out, total, "chars")
else:
    print("novels already present")
PY
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel.txt  --n_eval 256 --C 128
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel.txt  --n_eval 256 --C 32
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel.txt  --n_eval 256 --C 16
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel.txt  --n_eval 256 --C 8
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel.txt  --n_eval 256 --C 32 --policy lightest
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel2.txt --n_eval 256 --C 32
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text novel2.txt --n_eval 256 --C 128

# ---------------------------------------------------------------- SUMMARY
hr "DONE -- key verdict lines"
grep -n "VERDICT\|all 47 passed\|=== Table" "$LOG" || true
echo "Full log: $LOG"
