#!/usr/bin/env python
"""hopmem_refit.py -- spec 23.5 / 9: re-fit the LAW on the task, then the readout,
and report the SIGNED separation margin (Proposition H).

    python hopmem_refit.py --ckpt hopmem_theta.pt --center --also_omega --law_steps 300 --save refit.pt
    python hopmem_refit.py --synthetic --law_steps 60        # mechanics smoke test, no GPT-2

IMPORTANT (why the first attempt collapsed): Gamma must be fit on the CUE-FREE
MARGINAL law with COMPRESSION OFF -- exactly Stage P of hopmem.train().  Fitting Gamma
on compressed-state CONDITIONAL CE is not identifiable (spec 7) and has a degenerate
optimum: raise Gamma -> destroy every old atom -> every label becomes null -> abstain
on everything -> CE -> 0.  That drove Gamma 0.18 -> 2.46 and Sigma -19.5 -> -163.
The marginal objective below has no such collapse: with the recall target uniform over
age it drives Gamma toward 0, old tokens persist, and the cosine advantage of the
present target (the cue is its repeated copy) can finally dominate.

Pre-registered criterion: Sigma(beta) > 0 AND the perfect-separation kappa window
nonempty.  Hygiene (spec 17.7): CPU-generator randomness; present/absent decomposed;
surv beside block accuracy; tau fitted on the train pool only.
"""
import argparse
import math

import torch
import torch.nn.functional as F

import hopmem as H
import hopmem_lm as L


def sigma_margin(p, ep):
    B, T, _ = ep["Z"].shape
    ar = torch.arange(B, device=ep["Z"].device)
    pres = ep["tgt"] < T
    tgt = ep["tgt"].clamp_max(T - 1)
    la = H.log_doses(p, ep["s"], ep["t"], ep["t_q"])
    cc = torch.einsum("btd,bd->bt", ep["Z"], ep["q"])
    beta = float(p.beta)
    Lp = (beta * cc[ar, tgt] + la[ar, tgt])[pres]
    La = (beta * cc + la).max(-1).values[~pres]
    if not (Lp.numel() and La.numel()):
        return float("nan"), float("nan"), float("nan"), float("nan")
    lo_k, hi_k = float(La.max()) - beta, float(Lp.min()) - beta
    below = float((Lp < La.median()).double().mean())
    return float(Lp.min() - La.max()), lo_k, hi_k, below


def report_sigma(tag, p, ep):
    sig, lo_k, hi_k, below = sigma_margin(p, ep)
    print(f"   [{tag}] Sigma(beta={float(p.beta):.2f}) = {sig:+.2f} nats; "
          f"kappa window [{lo_k:.2f}, {hi_k:.2f}] "
          f"{'NONEMPTY' if lo_k < hi_k else 'EMPTY'}; "
          f"present below absent median {below:.1%}")
    return sig, lo_k < hi_k


def fit_marginal(p, pool, names, steps, lr, batch, gen, tag):
    """Stage P: cue-free marginal CE, COMPRESSION OFF.  Identifiable for Gamma."""
    if steps <= 0:
        return
    n = pool["Z"].shape[0]
    for n_, prm in p.named_parameters():
        prm.requires_grad_(n_ in names)
    prms = [x for x in p.parameters() if x.requires_grad]
    opt = torch.optim.Adam(prms, lr=lr)
    with torch.enable_grad():
        for it in range(steps):
            idx = torch.randint(0, n, (batch,), generator=gen).to(pool["Z"].device)
            ep = L.slice_ep(pool, idx)
            la = H.log_doses(p, ep["s"], ep["t"], ep["t_q"])
            lg = H.gibbs_logits(ep["Z"], la, ep["q"], p, cue_free=True)
            loss = F.cross_entropy(lg, ep["tgt"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prms, 5.0)
            opt.step()
            if it % max(1, steps // 8) == 0:
                print(f"   {tag} step {it:4d} ce {loss.item():.4f} "
                      f"Gamma={float(p.Gamma.detach()):.5f} omega={float(p.omega.detach()):.5f} "
                      f"kappa={float(p.kappa.detach()):.2f}")
    for prm in p.parameters():
        prm.requires_grad_(False)


def fit_readout(p, pool, names, steps, lr, batch, cal_C, policy, gen, tag):
    """Stage A: conditional CE on compressed states; readout only (law frozen)."""
    if steps <= 0:
        return
    n = pool["Z"].shape[0]
    for n_, prm in p.named_parameters():
        prm.requires_grad_(n_ in names)
    prms = [x for x in p.parameters() if x.requires_grad]
    opt = torch.optim.Adam(prms, lr=lr)
    with torch.enable_grad():
        for it in range(steps):
            idx = torch.randint(0, n, (batch,), generator=gen).to(pool["Z"].device)
            ep = L.slice_ep(pool, idx)
            sim = H.simulate_fusion(p, ep, cal_C, tau_dead=1.0, policy=policy)
            lg = H.gibbs_logits(sim["Z"], sim["la"], ep["q"], p)
            loss = F.cross_entropy(lg, sim["label"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prms, 5.0)
            opt.step()
            if it % max(1, steps // 8) == 0:
                print(f"   {tag} step {it:4d} ce {loss.item():.4f} "
                      f"beta={float(p.beta.detach()):.2f} kappa={float(p.kappa.detach()):.2f}")
    for prm in p.parameters():
        prm.requires_grad_(False)


def probe_caps(p, ep, caps, tau, N, policy, tag):
    for C in caps:
        r = L.probe(p, ep, C, tau, N, policy)
        print(f"   [{tag}] C={C:3d} surv {r['surv']:.3f} blk|surv {r['blk']:.3f} "
              f"cmt|surv {r['cmt']:.3f} pres {r['pres']:.4f} abs {r['abs']:.4f} "
              f"absn {r['absn']:.3f} ledger {r['led']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2"); ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--center", action="store_true"); ap.add_argument("--query_angle", type=float, default=0.0)
    ap.add_argument("--T", type=int, default=64); ap.add_argument("--span", type=int, default=4)
    ap.add_argument("--vlo", type=int, default=1000); ap.add_argument("--vhi", type=int, default=5000)
    ap.add_argument("--p_absent", type=float, default=0.2); ap.add_argument("--pool", type=int, default=256)
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cal_C", type=int, default=16); ap.add_argument("--caps", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--N", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", choices=list(H.POLICIES), default=H.DEFAULT_POLICY); ap.add_argument("--ckpt")
    ap.add_argument("--omega", type=float, default=0.01047); ap.add_argument("--Gamma", type=float, default=0.1811)
    ap.add_argument("--eps_bar", type=float, default=0.00068); ap.add_argument("--beta", type=float, default=20.70)
    ap.add_argument("--kappa", type=float, default=-17.41); ap.add_argument("--tau", type=float, default=0.6703)
    ap.add_argument("--law_steps", type=int, default=300); ap.add_argument("--law_lr", type=float, default=3e-2)
    ap.add_argument("--also_omega", action="store_true", help="train omega too (full Stage P)")
    ap.add_argument("--read_steps", type=int, default=200); ap.add_argument("--read_lr", type=float, default=3e-2)
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--rho_dup", type=float, default=0.5)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    if a.ckpt:
        p, tau, cfg = H.load_checkpoint(a.ckpt, dev); p = p.double()
        tau = tau if tau is not None else a.tau
    else:
        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,
                     beta=a.beta, kappa=a.kappa, dtype=torch.float64).to(dev)
        tau = a.tau
    for prm in p.parameters():
        prm.requires_grad_(False)

    gen = torch.Generator().manual_seed(a.seed + 777)
    if a.synthetic:
        print("SYNTHETIC smoke test (dup episodes; law already aligned here)")
        Zs = F.normalize(torch.randn(512, 64, generator=gen).double(), dim=-1)
        Qs = F.normalize(Zs + 0.3 * torch.randn(512, 64, generator=gen).double(), dim=-1)
        th_star = 2.0 * math.acos(1.0 - math.log(2.0) / float(p.beta))
        train = H.dup_episodes(Zs, Qs, max(a.pool, a.batch * 4), a.T, a.rho_dup,
                               th_star / 4.0, p_absent=a.p_absent, device="cpu")
        ev = H.dup_episodes(Zs, Qs, a.n, a.T, a.rho_dup, th_star / 4.0,
                            p_absent=a.p_absent, device="cpu")
        train = {k: v.to(dev) for k, v in train.items()}
        ev = {k: v.to(dev) for k, v in ev.items()}
    else:
        tok, lm = L.load_lm(a.model, dev)
        print(f"LM states: {a.model} layer {a.layer} centered={a.center}; "
              f"train pool {max(a.pool, a.batch*4)}, eval {a.n}")
        with torch.no_grad():
            train = L.recall_batch(a, tok, lm, dev, max(a.pool, a.batch * 4), gen)
            ev = L.recall_batch(a, tok, lm, dev, a.n, gen)

    print("\nBEFORE")
    sig0, ok0 = report_sigma("before", p, ev)
    probe_caps(p, ev, a.caps, tau, a.N, a.policy, "before")

    names = {"a_Gamma", "a_kappa"} | ({"a_omega"} if a.also_omega else set())
    print(f"\nLAW RE-FIT = Stage P ({a.law_steps} steps, cue-free marginal, COMPRESSION OFF, "
          f"trainable {sorted(names)}, lr {a.law_lr})")
    fit_marginal(p, train, names, a.law_steps, a.law_lr, a.batch, gen, "law")

    print(f"\nREADOUT RE-FIT = Stage A ({a.read_steps} steps, compressed conditional CE, a_beta/a_kappa)")
    fit_readout(p, train, {"a_beta", "a_kappa"}, a.read_steps, a.read_lr, a.batch,
                a.cal_C, a.policy, gen, "read")
    with torch.no_grad():
        idx = torch.arange(min(a.batch * 8, train["Z"].shape[0]), device=dev)
        tau = H.calibrate_tau_fused(p, L.slice_ep(train, idx), a.N, C=a.cal_C,
                                    passes=2, policy=a.policy)
    print(f"   fitted Gamma={float(p.Gamma):.5f} omega={float(p.omega):.5f} "
          f"beta={float(p.beta):.2f} kappa={float(p.kappa):.2f} tau={tau:.4g}")

    print("\nAFTER")
    sig1, ok1 = report_sigma("after", p, ev)
    probe_caps(p, ev, a.caps, tau, a.N, a.policy, "after")
    th_gate = math.acos(max(-1.0, min(1.0, 1.0 - 1.0 / float(p.beta))))
    print(f"   gate window after: theta_gate={th_gate:.3f} rad "
          f"(cos >= {1.0 - 1.0/float(p.beta):.4f}) -- merging reach at the fitted beta")

    print("\nVERDICT (pre-registered: Sigma > 0 AND kappa window nonempty)")
    print(f"   Sigma {sig0:+.2f} -> {sig1:+.2f} nats; window "
          f"{'nonempty' if ok0 else 'empty'} -> {'nonempty' if ok1 else 'empty'}")
    if sig1 > 0 and ok1:
        print("   LAW RE-FIT RESTORED SEPARABILITY on this eval pool. Replicate on a")
        print("   second device/seed before promoting to MEASURED (spec 17.7 rule 5).")
    else:
        print("   still inseparable on this pool: record the signed margin; importance")
        print("   alignment (not just Gamma) is the remaining lever.")

    if a.save:
        torch.save({"state": p.state_dict(), "gate_tau": tau, "read": p.read,
                    "config": {"diffusion": p.diffusion, "pure_writes": p.pure_writes,
                               "C": a.cal_C, "N": a.N},
                    "version": "v2.3.2-refit"}, a.save)
        print(f"   saved {a.save} (load with H.load_checkpoint)")


if __name__ == "__main__":
    main()