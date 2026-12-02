#!/usr/bin/env python
"""exp_notes.py -- note-taker stats in the REAL code (Tables 3.4 / 3.5 / 3.6).
   python exp_notes.py [--quick]"""
import argparse, math, random
import torch, torch.nn.functional as F
import hopmem as H
import hopmem_notes as N

FAM = ["lease","budget","alice","api","decision","vendor","standup","backup",
       "lease","roadmap","staging","alice","api","acme","standup","conference",
       "lease","staging","vendor","backup","roadmap","alice","api","standup",
       "lease","conference","staging","acme","backup","standup","roadmap","vendor",
       "lease","lease","api","standup","backup","roadmap","alice","acme"]

def encode(sents):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    Z = m.encode(sents, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    return torch.from_numpy(Z).double()

def params(beta=None, keep_kappa=False):
    b = beta if beta is not None else N.BETA_REF
    k = N.KAPPA_REF if (keep_kappa or beta is None) else N.rescale_kappa(b, 0.01047, 0.00068, 0.6703)
    p = H.Params(omega=0.01047, Gamma=0.1811, eps_bar=0.00068, beta=b, kappa=k, dtype=torch.float64)
    for q in p.parameters(): q.requires_grad_(False)
    return p, 0.6703

def stream(Z, C, importance, dt, p, tau, skip=None, drop_fam=None):
    mem = H.HopMem(p, Z.shape[1], C=C, tau=tau, dtype=torch.float64, policy="resfirst")
    prior = []
    for i in range(len(Z)):
        if i == skip or (drop_fam is not None and FAM[i] == drop_fam): continue
        z = F.normalize(Z[i], dim=-1)
        s = 1.0 if importance == "uniform" else N.novelty(prior, z)
        mem.write(z, s, mem.t + dt, prov=i); prior.append(z)
    return mem

def kept(mem):
    out = set()
    for at in mem.atoms: out |= set(at["prov"])
    return out

def score(k):
    fams = {FAM[i] for i in k}
    return len(fams), sum(1 for i in range(len(FAM)) if FAM[i] in fams) / len(FAM)

def ask(mem, zq, p, tau, dt):
    mem._advance(mem.t + max(dt, 1e-9))
    if not mem.atoms: return False, None
    Z, la = mem.Zs[None], mem.log_alpha[None]
    q = F.normalize(zq, dim=-1)[None]
    lg = H.gibbs_logits(Z, la, q, p); K = Z.shape[1]
    if float((lg[0, :K] - lg[0, K]).max()) <= math.log(tau): return False, None
    u = H.read(Z, la, q, p, 20)[0]
    return True, set(mem.atoms[int((mem.Zs @ u).argmax())]["prov"])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--text", default="week.md"); a = ap.parse_args()
    notes = N.note_lines(open(a.text, encoding="utf-8").read(), 3)
    assert len(notes) == len(FAM), f"{len(notes)} notes vs {len(FAM)} labels"
    Z = encode(notes); n = len(notes); p0, tau0 = params()
    counts = {f: FAM.count(f) for f in set(FAM)}
    order = sorted(counts, key=lambda f: -counts[f])

    print("\n=== Table 3.4  retention (families/12, coverage) ===")
    for imp in ("novelty", "uniform"):
        for dt in (1, 0):
            cells = [score(kept(stream(Z, C, imp, dt, p0, tau0))) for C in (4, 8, 12, 16)]
            print(f"HopMem {imp:8s} dt={dt}  " + "".join(f"{f}/ {c:.2f}   " for f, c in cells))
    fifo, rnd, orac = [], [], []
    for C in (4, 8, 12, 16):
        f_, c_ = score(set(range(n - C, n))); fifo.append(f"{f_}/ {c_:.2f}")
        random.seed(0); fs, cs = [], []
        for _ in range(200):
            f2, c2 = score(set(random.sample(range(n), C))); fs.append(f2); cs.append(c2)
        rnd.append(f"{sum(fs)/200:.1f}/ {sum(cs)/200:.2f}")
        orac.append(f"{C}/ {sum(counts[f] for f in order[:C])/n:.2f}")
    for nm, row in (("FIFO (last C)", fifo), ("Random-C (200)", rnd), ("Oracle families", orac)):
        print(f"{nm:22s}" + "".join(f"{x:<12s}" for x in row))
    if a.quick: return

    print("\n=== Table 3.5  query-level (leave-one-note-out, 40 cues) ===")
    for imp, dt in (("novelty", 1), ("uniform", 1), ("uniform", 0)):
        for C in (8, 12, 16):
            ok = hal = un = 0
            for i in range(n):
                mem = stream(Z, C, imp, dt, p0, tau0, skip=i)
                ans = any(FAM[j] == FAM[i] for j in kept(mem))
                cm, prov = ask(mem, Z[i], p0, tau0, dt)
                if not ans: un += 1; hal += int(cm)
                elif cm and prov and any(FAM[j] == FAM[i] for j in prov): ok += 1
            print(f"{imp:8s} dt={dt} C={C:<3d} correct {ok:>3d}   halluc {hal}/{un}")

    print("\n=== Table 3.6  beta/kappa trap (C=8, uniform, dt=0) ===")
    for b in (20.70, 16, 12, 8, 6):
        for keep in ((True,) if b == 20.70 else (True, False)):
            p, tau = params(beta=b, keep_kappa=keep)
            mem = stream(Z, 8, "uniform", 0, p, tau)
            fc = tot = 0
            for f in set(FAM):
                for i in [j for j in range(n) if FAM[j] == f]:
                    m2 = stream(Z, 8, "uniform", 0, p, tau, drop_fam=f)
                    cm, _ = ask(m2, Z[i], p, tau, 0); fc += int(cm); tot += 1
            print(f"beta {b:5.2f} kappa {float(p.kappa):7.2f} "
                  f"{'keep' if keep else 'rescaled':9s} merges {mem.n_fuse:3d} "
                  f"families {score(kept(mem))[0]:2d}  real-cue false {fc}/{tot}")

if __name__ == "__main__":
    main()
