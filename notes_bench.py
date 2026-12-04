#!/usr/bin/env python
"""notes_bench.py -- the note taker at real-life scale: 134 notes, 30 fact families, 60 questions.

    python notes_bench.py                         # full table for C = 16, 24, 32, 48
    python notes_bench.py --Cs 32 --show 10       # also print side-by-side answers (video demo)
    python notes_bench.py --embed hash            # offline smoke test only (geometry differs from MiniLM)

What it measures, at the end of the month (all 134 notes streamed in date order, one time step per note):

  RETENTION   families still represented in the bounded memory, and repeat-weighted coverage
              (HopMem vs FIFO-last-C vs random-C vs an oracle that keeps one note per large family)
  QUESTIONS   40 natural-language questions with a known answering family, 14 off-topic questions and 6
              near-miss questions (same topic, answer not in the notes). Per system:
                correct   committed and returned a note of the right family
                wrong     committed on an answerable question but returned another family
                missed    abstained although the answer was still in memory
                false     committed although the answer was NOT in memory (evicted) or does not exist
              Accuracy alone would reward forgetting, so correct and false commits are reported separately.

Systems: HopMem (uniform importance, the default), HopMem (novelty importance), FIFO + kNN threshold
(threshold tuned on these same questions, which FAVOURS the baseline), FIFO + kNN at HopMem's untuned
fresh-gate cosine (0.36), and an UNBOUNDED kNN + tuned threshold (an upper bound, not a bounded rival).
Everything is deterministic; there is no training.
"""
import argparse
import copy
import math
import random
import statistics

import notes_month as D

FAM = [f for _, f, _ in D.NOTES]
TEXT = [t for _, _, t in D.NOTES]
N_NOTES = len(FAM)
FAM_COUNT = {f: FAM.count(f) for f in set(FAM)}
GATE_COS = 0.36  # fresh-atom commit cosine of the shipped (beta=20.70, kappa=-17.41, tau=0.6703) gate


# ----------------------------------------------------------------------------- pure scoring (no torch)
def outcome(expected, inmem, commit, hit):
    """expected: family or None; inmem: is that family retained; commit: did the system answer; hit: right family."""
    if expected is None or not inmem:
        return "false" if commit else "ok_abstain"
    if not commit:
        return "missed"
    return "correct" if hit else "wrong"


def summarize(rows):
    """rows: list of dict(kind, expected, inmem, commit, hit); kind in answerable|offtopic|nearmiss."""
    s = dict(n_ans=0, covered=0, correct=0, wrong=0, missed=0, evicted=0, evicted_false=0,
             off=0, off_false=0, near=0, near_false=0)
    for r in rows:
        o = outcome(r["expected"], r["inmem"], r["commit"], r["hit"])
        if r["kind"] == "answerable":
            s["n_ans"] += 1
            if r["inmem"]:
                s["covered"] += 1
                s[o] += 1
            else:
                s["evicted"] += 1
                s["evicted_false"] += int(o == "false")
        elif r["kind"] == "offtopic":
            s["off"] += 1
            s["off_false"] += int(o == "false")
        else:
            s["near"] += 1
            s["near_false"] += int(o == "false")
    return s


def tune_theta(sim_rows):
    """sim_rows: list of (kind, expected, inmem, max_cos, best_family). Maximise correct - false commits."""
    best = None
    for th in [g / 100 for g in range(0, 101)]:
        c = f = 0
        for kind, exp, inmem, mx, bf in sim_rows:
            if mx > th:
                if exp is not None and inmem:
                    c += int(bf == exp)
                    # a wrong-family commit counts as neither correct nor (here) a hallucination
                else:
                    f += 1
        if best is None or (c - f) > best[0]:
            best = (c - f, th)
    return best[1]


def retention(kept, fams):
    """families represented and repeat-weighted coverage of a set of kept note indices."""
    fs = {FAM[i] for i in kept}
    return len(fs), sum(1 for i in range(N_NOTES) if FAM[i] in fs) / N_NOTES


# ----------------------------------------------------------------------------- torch part
def _lazy():
    global torch, F, H, N
    import torch
    import torch.nn.functional as F
    import hopmem as H
    import hopmem_notes as N
    return torch


def embed(texts, kind):
    Z = N.encode(texts, N.MINILM, kind).to(dtype=torch.float64)
    return F.normalize(Z, dim=-1)


def mk_params():
    p = H.Params(omega=0.01047, Gamma=0.1811, eps_bar=0.00068, beta=N.BETA_REF, kappa=N.KAPPA_REF,
                 dtype=torch.float64)
    for q in p.parameters():
        q.requires_grad_(False)
    return p, 0.6703


def stream(C, imp, dt, p, tau, Z):
    m = H.HopMem(p, Z.shape[1], C=C, tau=tau, dtype=torch.float64, policy="resfirst")
    prior = []
    for i in range(N_NOTES):
        z = F.normalize(Z[i], dim=-1)
        s = 1.0 if imp == "uniform" else N.novelty(prior, z)
        m.write(z, s, m.t + dt, prov=i)
        prior.append(z)
    return m


def kept_notes(m):
    out = set()
    for a in m.atoms:
        out |= set(a["prov"])
    return out


def hop_answer(m, q, p, tau, dt):
    """Ask one question of a COPY of the memory (the CLI loads the notebook fresh for every `ask`)."""
    with torch.no_grad():
        mm = copy.deepcopy(m)
        mm._advance(mm.t + max(dt, 1e-9))
        if not mm.atoms:
            return dict(commit=False, gap=None, prov=None)
        Zs, la = mm.Zs[None], mm.log_alpha[None]
        qq = q[None]
        lg = H.gibbs_logits(Zs, la, qq, p)
        K = Zs.shape[1]
        gap = float((lg[0, :K] - lg[0, K]).max())
        if gap <= math.log(tau):
            return dict(commit=False, gap=gap, prov=None)
        u = H.read(Zs, la, qq, p, 20)[0]
        k = int((mm.Zs @ u).argmax())
        return dict(commit=True, gap=gap, prov=sorted(mm.atoms[k]["prov"]))


def best_in(idx, Z, q):
    sims = Z[idx] @ q
    k = int(sims.argmax())
    return idx[k], float(sims[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", choices=["minilm", "hash"], default="minilm")
    ap.add_argument("--Cs", type=int, nargs="+", default=[16, 24, 32, 48])
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--show", type=int, default=0, help="print side-by-side answers for this many showcase questions")
    ap.add_argument("--show_C", type=int, default=32)
    ap.add_argument("--write_md", default=None, help="also write the notes as Markdown (for hopmem_notes.py)")
    a = ap.parse_args()
    _lazy()
    if a.write_md:
        D.write_md(a.write_md)
    torch.manual_seed(0)

    qs = ([("answerable", t, f) for t, f in D.QUESTIONS] + [("offtopic", t, None) for t in D.OFFTOPIC]
          + [("nearmiss", t, None) for t in D.NEARMISS])
    Z = embed(TEXT, a.embed)
    Q = embed([t for _, t, _ in qs], a.embed)
    p, tau = mk_params()
    print(f"{N_NOTES} notes, {len(set(FAM))} families, {len(D.QUESTIONS)} answerable + {len(D.OFFTOPIC)} off-topic "
          f"+ {len(D.NEARMISS)} near-miss questions; embeddings={a.embed}; beta={float(p.beta):.2f} "
          f"kappa={float(p.kappa):.2f} tau={tau}\n")

    # ---- geometry of the data (what limits merging and abstention)
    G = Z @ Z.T
    same, diff = [], []
    for i in range(N_NOTES):
        for j in range(i + 1, N_NOTES):
            (same if FAM[i] == FAM[j] else diff).append(float(G[i, j]))
    same_distinct = [float(G[i, j]) for i in range(N_NOTES) for j in range(i + 1, N_NOTES)
                     if FAM[i] == FAM[j] and TEXT[i] != TEXT[j]]
    gate_cos, merge_cos = 1 - 1 / float(p.beta), 0.868
    print("GEOMETRY (cosine similarity)")
    print(f"   same-family pairs {len(same)}: median {statistics.median(same):.3f}; "
          f"{sum(c >= gate_cos for c in same)} clear the merge gate ({gate_cos:.3f}); "
          f"identical texts excluded: {len(same_distinct)} pairs, median {statistics.median(same_distinct):.3f}, "
          f"{sum(c >= merge_cos for c in same_distinct)} above {merge_cos}")
    print(f"   different-family pairs {len(diff)}: median {statistics.median(diff):.3f}, max {max(diff):.3f}")
    for kind in ("answerable", "offtopic", "nearmiss"):
        idx = [i for i, (k, _, _) in enumerate(qs) if k == kind]
        mx = sorted(float((Z @ Q[i]).max()) for i in idx)
        print(f"   {kind:10s} question -> best note cosine: min {mx[0]:.3f}  median {statistics.median(mx):.3f}  max {mx[-1]:.3f}")
    print(f"   (the gate commits above about cosine {GATE_COS})\n")

    # ---- retention
    order = sorted(FAM_COUNT, key=lambda f: -FAM_COUNT[f])
    print("RETENTION  families kept of %d / repeat-weighted coverage" % len(FAM_COUNT))
    print(f"{'system':34s}" + "".join(f"C={c:<10d}" for c in a.Cs))
    mems = {}
    for imp in ("uniform", "novelty"):
        for C in a.Cs:
            mems[(imp, C)] = stream(C, imp, a.dt, p, tau, Z)
    for imp in ("uniform", "novelty"):
        print(f"{'HopMem ' + imp:34s}" + "".join("%-12s" % ("%d/ %.2f" % retention(kept_notes(mems[(imp, C)]), FAM))
                                                  for C in a.Cs))
    print(f"{'FIFO (last C notes)':34s}" + "".join("%-12s" % ("%d/ %.2f" % retention(range(N_NOTES - C, N_NOTES), FAM))
                                                  for C in a.Cs))
    rr = []
    for C in a.Cs:
        random.seed(0)
        v = [retention(random.sample(range(N_NOTES), C), FAM) for _ in range(200)]
        rr.append("%.1f/ %.2f" % (sum(x for x, _ in v) / 200, sum(y for _, y in v) / 200))
    print(f"{'Random-C (200 draws)':34s}" + "".join("%-12s" % x for x in rr))
    orc = []
    for C in a.Cs:
        top = order[:C]
        orc.append("%d/ %.2f" % (len(top), sum(FAM_COUNT[f] for f in top) / N_NOTES))
    print(f"{'Oracle (1 note per top family)':34s}" + "".join("%-12s" % x for x in orc))
    print("\nCOMPRESSION  merges / evictions / ledger (nats)")
    for imp in ("uniform", "novelty"):
        print(f"{'HopMem ' + imp:34s}" + "".join(
            "%-12s" % ("%d/%d/%.1f" % (mems[(imp, C)].n_fuse, mems[(imp, C)].n_evict, mems[(imp, C)].sum_delta))
            for C in a.Cs))

    # ---- questions
    print("\nQUESTIONS  (answerable: %d, of which the answer is still in memory = 'covered')" % len(D.QUESTIONS))
    hdr = (f"{'system':40s}{'covered':>8s}{'correct':>8s}{'wrong':>6s}{'missed':>7s}"
           f"{'false(evicted)':>16s}{'false(off-topic)':>18s}{'false(near-miss)':>18s}")
    shown = {}
    for C in a.Cs:
        print(f"\n--- C = {C} ---")
        print(hdr)
        systems = {}
        # HopMem variants
        for imp in ("uniform", "novelty"):
            m = mems[(imp, C)]
            kf = {FAM[i] for i in kept_notes(m)}
            rows, ans = [], []
            for i, (kind, text, exp) in enumerate(qs):
                r = hop_answer(m, Q[i], p, tau, a.dt)
                inmem = exp in kf if exp is not None else False
                hit = bool(r["commit"] and exp is not None and any(FAM[j] == exp for j in r["prov"]))
                rows.append(dict(kind=kind, expected=exp, inmem=inmem, commit=r["commit"], hit=hit))
                ans.append(r)
            systems[f"HopMem {imp}"] = rows
            shown[(f"HopMem {imp}", C)] = ans
        # kNN systems
        def knn_rows(idx, theta):
            rows, ans = [], []
            kf = {FAM[i] for i in idx}
            for i, (kind, text, exp) in enumerate(qs):
                j, mx = best_in(list(idx), Z, Q[i])
                commit = mx > theta
                inmem = exp in kf if exp is not None else False
                rows.append(dict(kind=kind, expected=exp, inmem=inmem, commit=commit,
                                 hit=bool(commit and exp is not None and FAM[j] == exp)))
                ans.append(dict(commit=commit, prov=[j], cos=mx))
            return rows, ans

        def tuned(idx):
            kf = {FAM[i] for i in idx}
            sr = []
            for i, (kind, text, exp) in enumerate(qs):
                j, mx = best_in(list(idx), Z, Q[i])
                sr.append((kind, exp, exp in kf if exp is not None else False, mx, FAM[j]))
            return tune_theta(sr)

        fifo = list(range(N_NOTES - C, N_NOTES))
        th = tuned(fifo)
        systems[f"FIFO + kNN, tuned theta={th:.2f}"], shown[("FIFO", C)] = knn_rows(fifo, th)
        systems[f"FIFO + kNN, theta={GATE_COS} (untuned)"], _ = knn_rows(fifo, GATE_COS)
        allidx = list(range(N_NOTES))
        th2 = tuned(allidx)
        systems[f"UNBOUNDED kNN, tuned theta={th2:.2f}"], _ = knn_rows(allidx, th2)
        for name, rows in systems.items():
            s = summarize(rows)
            print(f"{name:40s}{s['covered']:>5d}/{s['n_ans']:<2d}{s['correct']:>8d}{s['wrong']:>6d}{s['missed']:>7d}"
                  f"{s['evicted_false']:>9d}/{s['evicted']:<6d}{s['off_false']:>11d}/{s['off']:<6d}{s['near_false']:>11d}/{s['near']:<6d}")
    print("\ncovered = answerable questions whose family is still in the memory; false(evicted) = commits on answerable "
          "questions whose family was forgotten; the FIFO tuned threshold is fitted on these same questions (favours FIFO).")

    # ---- side by side
    if a.show:
        C = a.show_C if a.show_C in a.Cs else a.Cs[0]
        pick = ["when is standup", "what time does the database backup run", "what is the API rate limit",
                "when do I need to call the landlord", "who owns the migration runbook",
                "when does my passport expire", "what is the guest wifi password", "when is the weekly report due",
                "when does Priya start", "when is my dentist appointment", "what is the capital of France",
                "what is the population of Boston"]
        names = [t for _, t, _ in qs]
        hop, fifo_ans = shown[("HopMem uniform", C)], shown[("FIFO", C)]
        print(f"\nSIDE BY SIDE at C = {C}   (FIFO = last {C} notes + tuned kNN threshold; HopMem = bounded, merging memory)")
        for q in pick[:a.show]:
            i = names.index(q)
            kind, _, exp = qs[i]
            print(f"\nQ: \"{q}\"   [{'expected family: ' + exp if exp else 'no answer in the notes'}]")
            f = fifo_ans[i]
            print("   FIFO    : " + (f"ANSWER (cos {f['cos']:.2f}) \"{TEXT[f['prov'][0]]}\"" if f["commit"] else "ABSTAIN"))
            h = hop[i]
            if h["commit"]:
                prov = h["prov"]
                rep = max(prov, key=lambda j: float(Z[j] @ Q[i]))
                extra = f"  (+{len(prov) - 1} merged notes)" if len(prov) > 1 else ""
                print(f"   HopMem  : COMMIT gap {h['gap']:+.2f} \"{TEXT[rep]}\"{extra}")
            else:
                print("   HopMem  : ABSTAIN" + ("" if h["gap"] is None else f" (gap {h['gap']:+.2f})"))


if __name__ == "__main__":
    main()
