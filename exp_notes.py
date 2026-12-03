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
