#!/usr/bin/env python
"""hopmem_gpt2_demo.py -- video demo: frozen GPT-2 alone vs GPT-2 + HopMem on the copy task.

    # baseline: plain GPT-2 (no memory, no training, needs no checkpoint)
    python hopmem_gpt2_demo.py --mode base

    # best bounded run: GPT-2 + HopMem, C=32 (trains the 2-parameter adapter once, then caches it)
    python hopmem_gpt2_demo.py --ckpt refit_causal.pt --mode hopmem --C 32

    # best overall (nothing is ever compressed, C=128 > 104 tokens)
    python hopmem_gpt2_demo.py --ckpt refit_causal.pt --mode hopmem --C 128

Every sequence is 96 random tokens followed by an 8-token copy of a random earlier span.
GPT-2 cannot predict the copy; a memory that stored the earlier tokens can. For one held-out
sequence the script prints, for each copied token: its probability under GPT-2, its
probability under the mixture, the gate decision, and where in the sequence the memory
retrieved from. Then it prints the copied-span perplexity over all held-out sequences.

The data split, seeds and adapter training are identical to hopmem_lm_train.py --task copy,
so with the same --seed the aggregate numbers match that script's [eval] lines.
"""
import argparse
import math
import os

import torch
import torch.nn.functional as F

import hopmem as H
import hopmem_lm_train as T


@torch.no_grad()
def trace(ids, span, lm, layer, center, p, tau, C, policy, ad, mode, dev):
    """Same loop as hopmem_lm_train.run_sequence, but records one row per copied token."""
    logits, z, logp = T.base_forward(ids, lm, layer, center)
    L, V = logits.shape
    mem = H.HopMem(p, z.shape[1], C=C, tau=tau, dtype=torch.float64, device=dev, policy=policy)
    ln_tau = math.log(tau if tau is not None else 1.0)
    lam, temp = ad.lam.detach(), ad.temp.detach()
    lo, hi = span
    rows = []
    for t in range(L - 1):
        tgt = int(ids[t + 1])
        base_p = logp[t].exp()
        p_final = base_p
        commit, gap, src = None, None, None
        if mode == "hopmem" and mem.atoms:
            Z, la = mem.Zs[None], mem.log_alpha[None]
            lg = H.gibbs_logits(Z, la, z[t][None], p)[0]
            K = Z.shape[1]
            gap = float(lg[:K].max() - lg[K])
            w = F.softmax(lg[:K] * temp, dim=-1)
            pm = torch.zeros(V, device=dev, dtype=torch.float64)
            for c, at in enumerate(mem.atoms):
                prov = sorted(at["prov"])
                nxt = ids[torch.tensor(prov, device=dev) + 1]
                pm.index_add_(0, nxt, w[c].expand(len(prov)) / len(prov))
            g = torch.sigmoid(torch.as_tensor(gap - ln_tau, device=dev, dtype=torch.float64))
            commit = gap > ln_tau
            p_final = (1 - lam * g) * base_p + lam * g * pm
            top = int(lg[:K].argmax())
            src = sorted(mem.atoms[top]["prov"])
        if lo <= t + 1 < hi:
            rows.append(dict(pos=t + 1, tok=tgt, pb=float(base_p[tgt]), pf=float(p_final[tgt]),
                             commit=commit, gap=gap, src=src,
                             hit=(src is not None and any(int(ids[j + 1]) == tgt for j in src))))
        mem.write(z[t], float(-logp[t, tgt]), float(t), prov=t)
    return rows, len(mem.atoms)


def copied_span_ppl(ev, ev_sp, lm, a, p, tau, ad, mode, dev):
    tot_sp, n_sp, commits, nq, tot_all, n_all = 0.0, 0, 0, 0, 0.0, 0
    for ids, sp in zip(ev, ev_sp):
        ta, na, c, d, cm, q = T.run_sequence(ids.to(dev), sp, lm, a.layer, a.center, p, tau, a.C,
                                           a.policy, ad, mode, dev, need_grad=False)
        tot_all += float(ta)
        n_all += na
        tot_sp += float(c)
        n_sp += d
        commits += cm
        nq += q
    return math.exp(tot_sp / max(n_sp, 1)), commits / max(nq, 1), math.exp(tot_all / max(n_all, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "hopmem"], required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--center", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ckpt", default="refit_causal.pt")
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--policy", choices=list(H.POLICIES), default=H.DEFAULT_POLICY)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--span", type=int, default=8)
    ap.add_argument("--vlo", type=int, default=1000)
    ap.add_argument("--vhi", type=int, default=5000)
    ap.add_argument("--n_train", type=int, default=128)
    ap.add_argument("--n_eval", type=int, default=128)
    ap.add_argument("--train_steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.6703)
    ap.add_argument("--show", type=int, default=1, help="number of held-out sequences to print token by token")
    ap.add_argument("--adapter", default=None,
                    help="adapter cache file (default demo_adapter_C{C}_seed{seed}.pt)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed + 1)
    tok, lm = T.load_base(a.model, dev)

    p, tau = None, None
    if a.mode == "hopmem":
        p, tau, _ = H.load_checkpoint(a.ckpt, dev)
        p = p.double()
        tau = tau if tau is not None else a.tau
        for prm in p.parameters():
            prm.requires_grad_(False)
    else:  # parameters are unused in base mode but run_sequence still builds a (never read) memory
        p = H.Params(beta=20.70, kappa=-17.41, dtype=torch.float64).to(dev)
        for prm in p.parameters():
            prm.requires_grad_(False)
        tau = a.tau

    # identical data order to hopmem_lm_train.py --task copy
    tr, tr_sp = T.copy_batch(a.n_train, a.L, a.span, a.vlo, a.vhi, gen)
    ev, ev_sp = T.copy_batch(a.n_eval, a.L, a.span, a.vlo, a.vhi, gen)

    ad = T.Adapter().to(dev)
    if a.mode == "hopmem":
        cache = a.adapter or f"demo_adapter_C{a.C}_seed{a.seed}.pt"
        if os.path.exists(cache):
            ad.load_state_dict(torch.load(cache, map_location=dev))
            print(f"loaded trained adapter from {cache}")
        else:
            opt = torch.optim.Adam(ad.parameters(), lr=a.lr)
            print(f"training adapter ({a.train_steps} steps; lambda and temperature only)")
            for it in range(a.train_steps):
                k = int(torch.randint(0, len(tr), (1,), generator=gen).item())
                tot, n, _, _, _, _ = T.run_sequence(tr[k].to(dev), tr_sp[k], lm, a.layer, a.center,
                                                    p, tau, a.C, a.policy, ad, "hopmem", dev,
                                                    need_grad=True)
                loss = tot / max(n, 1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ad.parameters(), 5.0)
                opt.step()
                if it % max(1, a.train_steps // 4) == 0:
                    print(f"   step {it:4d} ce {float(loss.detach()):.3f} lam={float(ad.lam.detach()):.3f}")
            torch.save(ad.state_dict(), cache)
            print(f"saved adapter -> {cache}")
        print(f"\nsystem: GPT-2 + HopMem  C={a.C}  policy={a.policy}  beta={float(p.beta):.2f}  "
              f"tau={tau:.3g}  lambda={float(ad.lam.detach()):.3f}")
    else:
        print("\nsystem: plain GPT-2 (baseline, no memory)")

    for s in range(min(a.show, len(ev))):
        ids = ev[s].to(dev)
        rows, n_atoms = trace(ids, ev_sp[s], lm, a.layer, a.center, p, tau, a.C, a.policy, ad,
                              a.mode, dev)
        print(f"\nheld-out sequence {s}: {a.L} random tokens, then an {a.span}-token copy of an "
              f"earlier span" + (f"  (memory holds {n_atoms} atoms at the end)" if a.mode == "hopmem" else ""))
        if a.mode == "base":
            print(f"{'pos':>4} {'token':<14} {'P(token) GPT-2':>15}")
            for r in rows:
                print(f"{r['pos']:>4} {tok.decode([r['tok']])!r:<14} {r['pb']:>15.2e}")
        else:
            print(f"{'pos':>4} {'token':<14} {'GPT-2':>10} {'+HopMem':>10} {'x':>6}  {'gate':<8} "
                  f"{'gap':>7}  retrieved-from")
            for r in rows:
                if r["commit"] is None:
                    gate, gap, rf = "-", "", ""
                else:
                    gate = "COMMIT" if r["commit"] else "abstain"
                    gap = f"{r['gap']:+.2f}"
                    rf = (f"pos {r['src'][0]}" + (f"(+{len(r['src']) - 1})" if len(r["src"]) > 1 else "")
                          + (" -> correct token" if r["hit"] else ""))
                print(f"{r['pos']:>4} {tok.decode([r['tok']])!r:<14} {r['pb']:>10.2e} {r['pf']:>10.2e} "
                      f"{r['pf'] / max(r['pb'], 1e-30):>5.1f}x  {gate:<8} {gap:>7}  {rf}")

    ppl, commit, ppl_all = copied_span_ppl(ev, ev_sp, lm, a, p, tau, ad, a.mode, dev)
    print(f"\nAGGREGATE over {len(ev)} held-out sequences ({len(ev) * a.span} copied tokens)")
    print(f"   overall perplexity (all {a.L + a.span - 1} predicted positions): {ppl_all:.3f}")
    print(f"   copied-span perplexity: {ppl:.3f}" + (f"   (gate commit rate {commit:.3f})" if a.mode == "hopmem" else ""))


if __name__ == "__main__":
    main()