#!/usr/bin/env python
"""video_demos.py -- the TWO demo-video runs, with details, reproducing the slide stats.

DEMO 1  simple baseline : FIFO (keep the newest C notes) + a kNN threshold tuned on the
                          test questions, at C = 8.
DEMO 2  your best run   : HopMem, uniform importance, NO time decay, at C = 8 / 12 / 16.

Run from the repo root (needs hopmem.py, hopmem_notes.py, week.md, sentence-transformers):
    python video_demos.py                 # both demos + the results table
    python video_demos.py --trace         # also print the per-note keep/merge/evict trace
    python video_demos.py --questions 6   # example questions shown per demo

The scoring is the same protocol as exp_notes.py (leave-one-note-out, 40 cues, topic-level)
and tab34.py (repeat-weighted coverage), so it prints exactly the slide numbers:
    DEMO 1  FIFO  C=8 : 75% coverage, 24/40 correct, 5 of 12 topics lost
    DEMO 2  HopMem C=12: 95% coverage (FIFO 82%);  C=16: 38/40 (FIFO 32), ~2.5 nats
            C=8 tie 25 vs 24;   gains +1 / +4 / +6.
Deterministic, forced to CPU (the device the reported numbers used).
"""
import argparse
import math

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

import hopmem as H
import hopmem_notes as N

# Hand-labelled topic ("family") of each of the 40 notes in week.md, in order.
FAM = ["lease","budget","alice","api","decision","vendor","standup","backup",
       "lease","roadmap","staging","alice","api","acme","standup","conference",
       "lease","staging","vendor","backup","roadmap","alice","api","standup",
       "lease","conference","staging","acme","backup","standup","roadmap","vendor",
       "lease","lease","api","standup","backup","roadmap","alice","acme"]
N_NOTES = len(FAM)
ALL_FAM = set(FAM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true", help="print the per-note keep/merge/evict trace")
    ap.add_argument("--questions", type=int, default=4, help="example questions to show per demo")
    ap.add_argument("--Cs", type=int, nargs="+", default=[8, 12, 16])
    a = ap.parse_args()
    torch.manual_seed(0)

    notes = N.note_lines(open("week.md", encoding="utf-8").read(), 3)
    assert len(notes) == N_NOTES, f"expected 40 notes, got {len(notes)}"
    Z = torch.from_numpy(SentenceTransformer(N.MINILM, device="cpu").encode(
        notes, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)).double()

    # The shipped law / readout (identical to exp_notes.py mk()).
    p = H.Params(omega=0.01047, Gamma=0.1811, eps_bar=0.00068,
                 beta=N.BETA_REF, kappa=N.KAPPA_REF, dtype=torch.float64)
    for q in p.parameters():
        q.requires_grad_(False)
    tau = 0.6703
    ln_tau = math.log(tau)

    # ---- the exact primitives from exp_notes.py (uniform importance, dt = 0) ----
    def stream(C, skip=None, trace=False):
        m = H.HopMem(p, Z.shape[1], C=C, tau=tau, dtype=torch.float64, policy="resfirst")
        for i in range(N_NOTES):
            if i == skip:
                continue
            z = F.normalize(Z[i], dim=-1)
            f0, e0 = m.n_fuse, m.n_evict
            m.write(z, 1.0, m.t + 0.0, prov=i)
            if trace:
                ev = (["MERGE"] if m.n_fuse > f0 else []) + (["EVICT"] if m.n_evict > e0 else [])
                print(f"   [{i:2d}] atoms={len(m.atoms):2d}  "
                      f"{'+'.join(ev) if ev else 'keep':5s}  \"{notes[i]}\"")
        return m

    def kept(m):
        out = set()
        for at in m.atoms:
            out |= set(at["prov"])
        return out

    def ask(m, i):
        m._advance(m.t + 1e-9)
        if not m.atoms:
            return False, None, None
        Zs, la = m.Zs[None], m.log_alpha[None]
        q = F.normalize(Z[i], dim=-1)[None]
        lg = H.gibbs_logits(Zs, la, q, p)
        K = Zs.shape[1]
        gap = float((lg[0, :K] - lg[0, K]).max())
        if gap <= ln_tau:
            return False, None, gap
        u = H.read(Zs, la, q, p, 20)[0]
        prov = set(m.atoms[int((m.Zs @ u).argmax())]["prov"])
        return True, prov, gap

    def coverage(idx):
        fs = {FAM[i] for i in idx}
        cov = sum(1 for i in range(N_NOTES) if FAM[i] in fs) / N_NOTES
        return len(fs), cov

    def hopmem_qa(C):
        ok = wr = hal = un = 0
        ex = []
        for i in range(N_NOTES):
            m = stream(C, skip=i)
            k = kept(m)
            ans = any(FAM[j] == FAM[i] for j in k)
            cm, pr, gap = ask(m, i)
            if not ans:
                un += 1; hal += int(cm)
                v = "FALSE ANSWER (forgotten)" if cm else "ABSTAIN (forgotten)"
            elif cm:
                if pr and any(FAM[j] == FAM[i] for j in pr):
                    ok += 1; v = "CORRECT"
                else:
                    wr += 1; v = "WRONG TOPIC"
            else:
                v = "MISSED (still remembered)"
            ex.append((i, gap, v))
        return dict(ok=ok, wr=wr, hal=hal, un=un, ex=ex)

    def fifo_qa(C):
        rec = []
        for i in range(N_NOTES):
            kk = [j for j in range(N_NOTES) if j != i][-C:]
            cs = Z[kk] @ F.normalize(Z[i], dim=-1)
            mx = float(cs.max()); bf = FAM[kk[int(cs.argmax())]]
            an = any(FAM[j] == FAM[i] for j in kk)
            rec.append((i, mx, bf, an, FAM[i]))
        best = None
        for th in [g / 100 for g in range(101)]:
            c_ = h_ = 0
            for _, mx, f_, an, cf in rec:
                if mx > th:
                    if an and f_ == cf: c_ += 1
                    elif not an: h_ += 1
            if best is None or (c_ - h_) > best[0]:
                best = (c_ - h_, th, c_, h_)
        _, th, c_, h_ = best
        return dict(th=th, correct=c_, halluc=h_, rec=rec)

    def fifo_verdict(mx, bf, an, cf, th):
        if mx <= th:
            return "ABSTAIN (forgotten)" if not an else "ABSTAIN (still remembered)"
        if an and bf == cf: return "CORRECT"
        if not an: return "FALSE ANSWER (forgotten)"
        return "WRONG TOPIC"

    def show_examples(items, n):
        seen, picked = set(), []
        for it in items:
            v = it[-1]
            if v not in seen:
                seen.add(v); picked.append(it)
            if len(picked) >= n:
                break
        return picked

    # ---- compute everything ----
    R = {}
    for C in a.Cs:
        mf = stream(C)                       # full 40-note stream (coverage + ledger)
        hf, hc = coverage(kept(mf))
        ff, fc = coverage(range(N_NOTES - C, N_NOTES))
        R[C] = dict(mem=mf, hop_fam=hf, hop_cov=hc, fifo_fam=ff, fifo_cov=fc,
                    hqa=hopmem_qa(C), fqa=fifo_qa(C))

    bar = "=" * 78
    # ============================ DEMO 1 ============================
    C0 = a.Cs[0]
    r = R[C0]
    fifo_kept = list(range(N_NOTES - C0, N_NOTES))
    lost = sorted(ALL_FAM - {FAM[i] for i in fifo_kept})
    print(bar); print(f"DEMO 1  -  SIMPLE BASELINE: FIFO (keep the newest {C0} notes), C = {C0}"); print(bar)
    print(f"The {C0} slots hold only the last {C0} notes (Friday):")
    for i in fifo_kept:
        print(f"   [{i:2d}] ({FAM[i]:9s}) \"{notes[i]}\"")
    print(f"\nTopics kept : {r['fifo_fam']} of {len(ALL_FAM)}")
    print(f"Topics LOST : {len(lost)} of {len(ALL_FAM)}  ->  {', '.join(lost)}")
    print(f"Coverage    : {r['fifo_cov']*100:.0f}% of the week still represented")
    fq = r["fqa"]
    print(f"\nAnswering the 40 questions (leave-one-note-out, topic-level):")
    print(f"   kNN threshold tuned ON these questions: theta = {fq['th']:.2f}")
    print(f"   CORRECT {fq['correct']} / {N_NOTES}    false commits on forgotten topics: {fq['halluc']}")
    print(f"\nExample questions:")
    fitems = [(i, mx, fifo_verdict(mx, bf, an, cf, fq["th"])) for i, mx, bf, an, cf in fq["rec"]]
    for i, mx, v in show_examples(fitems, a.questions):
        print(f"   cue [{i:2d}] \"{notes[i]}\"")
        print(f"        best cos {mx:.2f} vs theta {fq['th']:.2f}  ->  {v}")

    # ============================ DEMO 2 ============================
    print("\n" + bar); print("DEMO 2  -  HOPMEM: bounded merging memory (uniform importance, NO time decay)"); print(bar)
    Cbest = max(a.Cs)
    mb = R[Cbest]["mem"]
    if a.trace:
        print(f"\nStreaming the week into C = {Cbest} slots (keep / merge / evict):")
        stream(Cbest, trace=True)
    print(f"\nAt C = {Cbest}: {mb.n_fuse} merges, {mb.n_evict} evictions, "
          f"ledger {mb.sum_delta:.1f} nats of evidence given up ({mb.sum_delta:.4f} exact)")
    print(f"   {len(mb.atoms)} atoms cover {len(kept(mb))} of the 40 notes; "
          f"{len(mb.destroyed)} notes forgotten")
    if mb.destroyed:
        print("   What it forgot:")
        for j in sorted(mb.destroyed):
            print(f"      [{j:2d}] ({FAM[j]:9s}) \"{notes[j]}\"")

    print(f"\nCoverage and accuracy vs FIFO at each capacity:")
    print(f"   {'C':>3} | {'HopMem cov':>10} {'FIFO cov':>9} | {'HopMem':>7} {'FIFO':>6} {'gain':>5} | ledger(nats)")
    for C in a.Cs:
        r = R[C]; hq = r["hqa"]; fq = r["fqa"]
        gain = hq["ok"] - fq["correct"]
        print(f"   {C:>3} | {r['hop_cov']*100:>9.0f}% {r['fifo_cov']*100:>8.0f}% | "
              f"{hq['ok']:>4}/40 {fq['correct']:>3}/40 {gain:>+5d} | {r['mem'].sum_delta:.2f}")

    # explicit slide headlines
    if 12 in R:
        r12 = R[12]
        print(f"\n   -> {r12['hop_cov']*100:.0f}% of the week represented at C=12 (FIFO {r12['fifo_cov']*100:.0f}%)")
    if 16 in R:
        r16 = R[16]
        print(f"   -> {r16['hqa']['ok']}/40 correct at C=16 (FIFO {r16['fqa']['correct']}), "
              f"{r16['mem'].sum_delta:.1f} nats of evidence given up")

    print(f"\nExample questions at C = {Cbest} (gate commits iff gap > ln tau = {ln_tau:+.3f}):")
    hitems = [(i, gap, v) for i, gap, v in R[Cbest]["hqa"]["ex"]]
    for i, gap, v in show_examples(hitems, a.questions):
        g = "  n/a" if gap is None else f"{gap:+.2f}"
        print(f"   cue [{i:2d}] \"{notes[i]}\"")
        print(f"        gate gap {g}  ->  {v}")

    # ============================ RESULTS ============================
    print("\n" + bar); print("RESULTS  -  more correct answers as capacity grows (40 questions / setting)"); print(bar)
    for C in a.Cs:
        hq = R[C]["hqa"]; fq = R[C]["fqa"]
        print(f"   C = {C:>2}:  HopMem {hq['ok']:>2}/40  vs  FIFO {fq['correct']:>2}/40   ->  {hq['ok']-fq['correct']:+d}")
    hq8 = R[C0]["hqa"]
    print(f"\n   At C = {C0} it is only a tie, {hq8['ok']} vs {R[C0]['fqa']['correct']}.")
    print(f"   Gate weakness at C={C0}: {hq8['hal']}/{hq8['un']} forgotten-topic questions still answered.")
    false_ex = [it for it in hq8["ex"] if it[-1].startswith("FALSE")]
    if false_ex:
        i, gap, v = false_ex[0]
        print(f"      e.g. cue [{i:2d}] \"{notes[i]}\"  ->  gate gap {gap:+.2f}, {v}")
    print("\nScoring: topic-level, one synthetic week; FIFO threshold tuned on the test questions.")


if __name__ == "__main__":
    main()
