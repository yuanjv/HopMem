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
