#!/usr/bin/env python
"""hopmem_generate_demo.py -- video demo: the SAME prompt and SAME seed, GPT-2 alone vs GPT-2 + HopMem.

    python hopmem_generate_demo.py --seed 0                    # both runs, one after the other
    python hopmem_generate_demo.py --seed 0 --mode base        # baseline only
    python hopmem_generate_demo.py --seed 0 --mode hopmem      # HopMem only
    python hopmem_generate_demo.py --seed 0 --lam 0.3          # stronger memory, for a visible effect

Both runs sample with an identically seeded random generator, the same temperature and the same
top-k, so any difference in the text comes only from the memory. HopMem keeps at most C atoms of
the prompt and of the text generated so far; at each step it mixes its next-token distribution
into GPT-2's, p = (1 - lam*g) p_gpt2 + lam*g p_mem, exactly as in hopmem_lm_train.py.

lambda: by default the value trained on the copy task is loaded from --adapter (written by
hopmem_gpt2_demo.py). That value is small (about 0.03), so the text may be identical or nearly
so. --lam overrides it; larger values are a DEMO setting, not a tuned one.

This is a qualitative demonstration. The report's quantitative results are teacher-forced
perplexities; nothing here measures generation quality.
"""
import argparse
import math
import os

import torch
import torch.nn.functional as F

import hopmem as H
import hopmem_lm_train as T

FILLER = [
    "The cafeteria will serve soup on Tuesdays and sandwiches on Thursdays this quarter.",
    "Parking permits for the north garage are renewed each September at the front desk.",
    "The microscope in the second-floor bay needs a new bulb, and a request has been filed.",
    "Janet from facilities reminded everyone that the freight elevator is closed for repairs.",
    "Visitors must sign in at reception and wear a badge at all times inside the building.",
    "The weekly seminar moved to Friday afternoon because the main auditorium is being painted.",
    "Please recycle cardboard in the blue bins and glass in the grey bins by the loading dock.",
    "A new printer was installed near the kitchen and works with both laptops and tablets.",
    "The library extended its hours during exam season and added two quiet study rooms.",
    "Bicycle racks were moved next to the east entrance after several complaints about rain.",
    "Anyone interested in the hiking trip should add their name to the sheet in the lounge.",
    "The annual safety drill is scheduled for the second week of October, rain or shine.",
    "Remember to water the plants in the atrium when you pass them on a hot afternoon.",
    "The thermostat on the third floor is controlled centrally and cannot be adjusted locally.",
    "Lost property is kept in the cabinet behind reception for thirty days and then donated.",
    "Tea and coffee supplies are restocked on Mondays, and the good biscuits go quickly.",
    "The shuttle bus to the train station leaves every twenty minutes between eight and six.",
    "Our neighbours upstairs are running a small robotics club open to all staff and students.",
    "The fire exits on the west side were repainted, so please do not block the new markings.",
    "Feedback on the new intranet is welcome and can be left in the suggestion box or by email.",
]
LONG_PROMPT = (
    "Lab notice: the access code for room 4471 is QX7-3491-LM and the server is hz-prod-0417. "
    "Please do not share them. " + " ".join(FILLER) +
    " Reminder for new staff: the access code for room 4471 is")

DEFAULT_PROMPT = (
    "Lab notice: the access code for room 4471 is QX7-3491-LM and the server is hz-prod-0417. "
    "Please do not share them. Reminder for new staff: the access code for room 4471 is"
)


@torch.no_grad()
def generate(prompt_ids, n_new, lm, a, p, tau, lam, temp_mem, mode, seed, dev):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = prompt_ids.clone().to(dev)
    logits, z, logp = T.base_forward(ids, lm, a.layer, a.center)
    mem = None
    if mode == "hopmem":
        mem = H.HopMem(p, z.shape[1], C=a.C, tau=tau, dtype=torch.float64, device=dev, policy=a.policy)
        for t in range(len(ids) - 1):  # the prompt is read first: write position t with the surprise of token t+1
            mem.write(z[t], float(-logp[t, ids[t + 1]]), float(t), prov=t)
    ln_tau = math.log(tau)
    rows = []
    for step in range(n_new):
        n = len(ids)
        base_p = logp[-1].exp()
        p_final, gate, gap, src = base_p, None, None, None
        if mem is not None and mem.atoms:
            Z, la = mem.Zs[None], mem.log_alpha[None]
            lg = H.gibbs_logits(Z, la, z[-1][None], p)[0]
            K = Z.shape[1]
            gap = float(lg[:K].max() - lg[K])
            w = F.softmax(lg[:K] * temp_mem, dim=-1)
            pm = torch.zeros(base_p.shape[0], device=dev, dtype=torch.float64)
            for c, at in enumerate(mem.atoms):
                prov = sorted(at["prov"])
                nxt = ids[torch.tensor(prov, device=dev) + 1]
                pm.index_add_(0, nxt, w[c].expand(len(prov)) / len(prov))
            g = torch.sigmoid(torch.as_tensor(gap - ln_tau, device=dev, dtype=torch.float64))
            p_final = (1 - lam * g) * base_p + lam * g * pm
            gate = gap > ln_tau
            top = int(lg[:K].argmax())
            src = sorted(mem.atoms[top]["prov"])
        # sample from p_final with temperature and top-k; the generator is seeded identically in both runs
        lp = torch.log(p_final.clamp_min(1e-30)) / a.temperature
        if a.top_k > 0:
            kth = torch.topk(lp, a.top_k).values[-1]
            lp = lp.masked_fill(lp < kth, float("-inf"))
        probs = F.softmax(lp, dim=-1).float().cpu()
        tok = int(torch.multinomial(probs, 1, generator=gen).item())
        rows.append(dict(step=step, tok=tok, pb=float(base_p[tok]), pf=float(p_final[tok]), gate=gate,
                         gap=gap, src=src, proposed=(int(ids[src[0] + 1]) if src else None)))
        if mem is not None:  # write position n-1 (its successor is the token just sampled) after the query
            mem.write(z[-1], float(-logp[-1, tok]), float(n - 1), prov=n - 1)
        ids = torch.cat([ids, torch.tensor([tok], device=dev)])
        logits, z, logp = T.base_forward(ids, lm, a.layer, a.center)
    return ids, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["both", "base", "hopmem"], default="both")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--preset", choices=["short", "long"], default="short",
                    help="short: the fact is 40 tokens before the question; long: ~300 tokens of unrelated text in between")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="run several seeds and tally")
    ap.add_argument("--expect", default="QX7-3491-LM", help="string the continuation should reproduce ('' to disable)")
    ap.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--new_tokens", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--center", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ckpt", default="refit_causal.pt")
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--policy", choices=list(H.POLICIES), default=H.DEFAULT_POLICY)
    ap.add_argument("--tau", type=float, default=0.6703)
    ap.add_argument("--lam", type=float, default=None, help="override the memory mixing weight")
    ap.add_argument("--adapter", default="demo_adapter_C32_seed0.pt")
    ap.add_argument("--rows", type=int, default=12, help="memory-trace rows to print")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, lm = T.load_base(a.model, dev)
    if a.prompt is None:
        a.prompt = LONG_PROMPT if a.preset == "long" else DEFAULT_PROMPT
    seeds = a.seeds if a.seeds is not None else [a.seed]
    prompt_ids = tok(a.prompt, return_tensors="pt").input_ids[0]
    shown = a.prompt if len(a.prompt) < 400 else a.prompt[:150] + " [...] " + a.prompt[-110:]
    print(f"prompt ({len(prompt_ids)} tokens, seeds {seeds}, temperature {a.temperature}, top-k {a.top_k}):")
    print(f"  {shown}\n")

    p, tau, lam, temp_mem = None, a.tau, 0.0, 1.0
    if a.mode in ("both", "hopmem"):
        p, tau, _ = H.load_checkpoint(a.ckpt, dev)
        p = p.double()
        tau = tau if tau is not None else a.tau
        for prm in p.parameters():
            prm.requires_grad_(False)
        ad = T.Adapter()
        if os.path.exists(a.adapter):
            ad.load_state_dict(torch.load(a.adapter, map_location="cpu"))
            lam, temp_mem = float(ad.lam.detach()), float(ad.temp.detach())
            src = f"trained adapter {a.adapter}"
        else:
            lam, temp_mem = 0.3, 1.0
            src = f"default demo value (no {a.adapter} found)"
        if a.lam is not None:
            lam, src = a.lam, "--lam override"
        print(f"HopMem: C={a.C} policy={a.policy} beta={float(p.beta):.2f} tau={tau:.3g} "
              f"lambda={lam:.3f} ({src})\n")

    hits = {"base": 0, "hopmem": 0}
    modes = ["base", "hopmem"] if a.mode == "both" else [a.mode]
    for sd in seeds:
        results = {}
        print(f"################ seed {sd} ################")
        for mode in modes:
            ids, rows = generate(prompt_ids, a.new_tokens, lm, a, p, tau, lam, temp_mem, mode, sd, dev)
            results[mode] = (ids, rows)
            text = tok.decode(ids[len(prompt_ids):]).replace("\n", " ")
            ok = bool(a.expect) and a.expect in text
            hits[mode] += int(ok)
            name = "GPT-2 alone" if mode == "base" else "GPT-2 + HopMem"
            tag = f"   [{'contains' if ok else 'MISSING'} {a.expect}]" if a.expect else ""
            print(f"=== {name} ==={tag}\n{text}\n")
        if a.trace and "hopmem" in results and len(seeds) == 1:
            rows = results["hopmem"][1]
            print("HopMem trace (first generated tokens): P under GPT-2 alone, P under the mixture, gate, retrieval")
            print(f"{'#':>3} {'token':<12} {'GPT-2':>9} {'+HopMem':>9}  {'gate':<8} {'gap':>6}  retrieved-from -> proposed token")
            for r in rows[:a.rows]:
                gate = "-" if r["gate"] is None else ("COMMIT" if r["gate"] else "abstain")
                gap = "" if r["gap"] is None else f"{r['gap']:+.2f}"
                rf = "" if r["src"] is None else f"pos {r['src'][0]} -> {tok.decode([r['proposed']])!r}"
                print(f"{r['step']:>3} {tok.decode([r['tok']])!r:<12} {r['pb']:>9.2e} {r['pf']:>9.2e}  {gate:<8} {gap:>6}  {rf}")
        if len(results) == 2:
            b, h = results["base"][0], results["hopmem"][0]
            n0 = len(prompt_ids)
            diff = [k for k in range(n0, len(b)) if int(b[k]) != int(h[k])]
            print(f"\nfirst differing generated token: #{diff[0] - n0}; {len(diff)} of {len(b) - n0} tokens differ\n" if diff
                  else "\nthe two generations are identical\n")
    if a.expect and len(seeds) > 1:
        print(f"TALLY over {len(seeds)} seeds: continuation contains {a.expect!r}")
        for mode in modes:
            print(f"   {'GPT-2 alone' if mode == 'base' else 'GPT-2 + HopMem':<16} {hits[mode]} / {len(seeds)}")


if __name__ == "__main__":
    main()