#!/usr/bin/env python
"""notes_demo.py -- video demo: the SAME month of notes and the SAME questions, two bounded notebooks.

    # simple baseline: keep only the newest C notes, answer by nearest note above a cosine threshold
    python notes_demo.py --system fifo   --C 32

    # HopMem: keep at most C atoms (merge repeats, evict the lightest), abstain through the gate
    python notes_demo.py --system hopmem --C 32

Both stream the 134 notes of month.md in date order into a notebook of C = 32 slots, then answer the
same 12 showcase questions (add --all for all 60). Each answer is checked against the hand labels:
CORRECT, WRONG NOTE, MISSED, FALSE ANSWER (committed when it should not have), or ABSTAIN.
The baseline threshold is HopMem's untuned fresh-gate cosine (0.36), so neither side is tuned on the questions.
Embeddings: MiniLM (the default). --embed hash is only an offline smoke test.
"""
import argparse

import notes_bench as B
import notes_month as D

SHOW = ["when is standup", "what time does the database backup run", "what is the API rate limit",
        "when do I need to call the landlord", "who owns the migration runbook",
        "what is the deadline for renewing the lease", "when does Priya start",
        "when is my dentist appointment", "when does my passport expire", "what is the guest wifi password",
        "what is the capital of France", "what is the population of Boston"]


def verdict(kind, o):
    """Human label for an outcome (see notes_bench.outcome)."""
    if o == "correct":
        return "CORRECT"
    if o == "wrong":
        return "WRONG NOTE"
    if o == "missed":
        return "MISSED (it was still remembered)"
    if o == "false":
        return "FALSE ANSWER (the fact was forgotten)" if kind == "answerable" else "FALSE ANSWER (nothing to find)"
    return "ABSTAIN (fact was forgotten)" if kind == "answerable" else "ABSTAIN (correct)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["fifo", "hopmem"], required=True)
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--theta", type=float, default=B.GATE_COS, help="baseline cosine threshold")
    ap.add_argument("--embed", choices=["minilm", "hash"], default="minilm")
    ap.add_argument("--all", action="store_true", help="print all 60 questions, not just the showcase")
    a = ap.parse_args()
    B._lazy()
    torch = B.torch

    qs = ([("answerable", t, f) for t, f in D.QUESTIONS] + [("offtopic", t, None) for t in D.OFFTOPIC]
          + [("nearmiss", t, None) for t in D.NEARMISS])
    Z = B.embed(B.TEXT, a.embed)
    Q = B.embed([t for _, t, _ in qs], a.embed)
    p, tau = B.mk_params()
    n = B.N_NOTES

    if a.system == "hopmem":
        m = B.stream(a.C, "uniform", 1.0, p, tau, Z)
        kept = sorted(B.kept_notes(m))
        title = "HopMem notebook"
    else:
        m, kept = None, list(range(n - a.C, n))
        title = f"Baseline notebook: the newest {a.C} notes (FIFO), cosine threshold {a.theta}"
    kept_fams = {B.FAM[i] for i in kept}
    print(f"=== {title} ===")
    print(f"streamed {n} notes (20 days) into {a.C} slots")
    if m is not None:
        print(f"memory: {len(m.atoms)} atoms covering {len(kept)} notes; {m.n_fuse} merges, {m.n_evict} evictions, "
              f"ledger {m.sum_delta:.2f} nats")
    print(f"distinct facts still remembered: {len(kept_fams)} of {len(set(B.FAM))}\n")

    rows, lines = [], {}
    for i, (kind, text, exp) in enumerate(qs):
        if a.system == "hopmem":
            r = B.hop_answer(m, Q[i], p, tau, 1.0)
            commit, prov = r["commit"], r["prov"]
            rep = max(prov, key=lambda j: float(Z[j] @ Q[i])) if commit else None
            info = f"gate COMMIT (gap {r['gap']:+.2f})" if commit else (
                "gate ABSTAIN" + ("" if r["gap"] is None else f" (gap {r['gap']:+.2f})"))
            extra = f"  (+{len(prov) - 1} merged notes)" if commit and len(prov) > 1 else ""
            hit = bool(commit and exp is not None and any(B.FAM[j] == exp for j in prov))
        else:
            j, mx = B.best_in(kept, Z, Q[i])
            commit = mx > a.theta
            rep = j if commit else None
            info = f"nearest note cos {mx:.2f} " + ("above" if commit else "below") + f" threshold {a.theta}"
            extra = ""
            hit = bool(commit and exp is not None and B.FAM[j] == exp)
        inmem = exp in kept_fams if exp is not None else False
        o = B.outcome(exp, inmem, commit, hit)
        rows.append(dict(kind=kind, expected=exp, inmem=inmem, commit=commit, hit=hit))
        ans = f'"{B.TEXT[rep]}"{extra}' if commit else "no note returned"
        lines[text] = f'Q: "{text}"\n   {info}\n   -> {ans}\n   [{verdict(kind, o)}]'

    for text in ([t for _, t, _ in qs] if a.all else SHOW):
        print(lines[text] + "\n")

    s = B.summarize(rows)
    print(f"SUMMARY ({a.system}, C = {a.C}, 60 questions)")
    print(f"   facts still remembered : {s['covered']} of {s['n_ans']} answerable questions have their fact in memory")
    print(f"   answered correctly     : {s['correct']} of {s['n_ans']}   (wrong note {s['wrong']}, missed {s['missed']})")
    print(f"   false answers          : {s['evicted_false']} on forgotten facts, {s['off_false']} of {s['off']} off-topic, "
          f"{s['near_false']} of {s['near']} near-miss")


if __name__ == "__main__":
    main()
