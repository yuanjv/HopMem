#!/usr/bin/env python
"""hopmem_lm_train.py -- the shipped mini-LM demo: a tiny trainable HopMem memory
adapter on a frozen base LM, measuring the held-out PERPLEXITY benefit (spec 23.8).

    python hopmem_lm_train.py --ckpt refit.pt --task copy --train_steps 200 --save adapter.pt
    python hopmem_lm_train.py --ckpt refit.pt --task text                 # fetches a public-domain text if absent
    python hopmem_lm_train.py --ckpt refit.pt --task text --text corpus1.txt
    python hopmem_lm_train.py --ckpt refit.pt --task copy --sweep_C 8 16 32 64

Mechanism (the 23.7 untie -> induction, not recall):
  keys   = HopMem atom directions z_j (centered hidden states)
  values = the NEXT-token distribution from each atom's provenance (token j+1)
  read   = Gibbs posterior over atoms; soft abstention gate g = sigmoid(gap - ln tau)
  output = (1 - lam*g) * p_base + lam*g * p_copy

Importance alignment: write position j with surprise s_j = NLL_base(token j+1), so the
bounded memory keeps the HARD cases. Causal: query with positions < t, then write t.
Comparators: base LM / +HopMem (gated) / +forced (no abstention).
NOTE: forced mode reuses the lambda/temperature trained for gated mode (it is never trained
itself), so forced-vs-gated compares different effective lambdas; read it as a diagnostic only.
"""
import argparse
import math
import os

import torch
import torch.nn.functional as F

import hopmem as H

LEGACY_CENTER = False

# Public domain: Pride and Prejudice (Austen, 1813), Project Gutenberg #1342.
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
FALLBACK_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife. However little known the feelings or views of "
    "such a man may be on his first entering a neighbourhood, this truth is so well fixed "
    "in the minds of the surrounding families, that he is considered the rightful "
    "property of some one or other of their daughters. "
    "\"My dear Mr. Bennet,\" said his lady to him one day, \"have you heard that "
    "Netherfield Park is let at last?\" Mr. Bennet replied that he had not. \"But it is,\" "
    "returned she; \"for Mrs. Long has just been here, and she told me all about it.\" "
    "Mr. Bennet made no answer. \"Do you not want to know who has taken it?\" cried his "
    "wife impatiently. \"You want to tell me, and I have no objection to hearing it.\" "
    "This was invitation enough. \"Why, my dear, you must know, Mrs. Long says that "
    "Netherfield is taken by a young man of large fortune from the north of England; "
    "that he came down on Monday in a chaise and four to see the place, and was so much "
    "delighted with it, that he agreed with Mr. Morris immediately; that he is to take "
    "possession before Michaelmas, and some of his servants are to be in the house by "
    "the end of next week.\" "
) * 8


def fetch_text(path=None, url=GUTENBERG_URL):
    if path and os.path.exists(path):
        txt = open(path, encoding="utf-8").read()
        if len(txt) < 20000:
            print(f"WARNING: {path} is only {len(txt)} chars; using it as given (short text = noisy ppl).")
        return txt
    import urllib.request
    try:
        raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
        s = raw.find("*** START")
        e = raw.find("*** END")
        if s != -1:
            raw = raw[raw.find("\n", s) + 1:]
        if e != -1:
            raw = raw[:e]
        raw = raw.strip()
        if len(raw) > 1000:
            open(path or "real_text.txt", "w", encoding="utf-8").write(raw)
            print(f"   fetched public-domain text -> {path or 'real_text.txt'} ({len(raw)} chars)")
            return raw
    except Exception as ex:
        print(f"WARNING: text fetch failed ({ex}); using bundled public-domain sample.")
    return FALLBACK_TEXT


def load_base(model, dev):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model).to(dev).eval()
    for prm in lm.parameters():
        prm.requires_grad_(False)
    return tok, lm


@torch.no_grad()
def base_forward(ids, lm, layer, center):
    out = lm(ids[None], output_hidden_states=True)
    logits = out.logits[0].double()
    h = out.hidden_states[layer][0].double()
    if center:
        if LEGACY_CENTER:
            h = h - h.mean(0, keepdim=True)
        else:
            csum = h.cumsum(0)
            cnt = torch.arange(1, h.shape[0] + 1, device=h.device, dtype=h.dtype)[:, None]
            h = h - csum / cnt
    z = F.normalize(h, dim=-1)
    logp = F.log_softmax(logits, dim=-1)
    return logits, z, logp


def copy_batch(n, L, span, vlo, vhi, gen):
    seqs, spans = [], []
    for _ in range(n):
        base = torch.randint(vlo, vhi, (L,), generator=gen)
        i = int(torch.randint(0, L - span + 1, (1,), generator=gen).item())
        seqs.append(torch.cat([base, base[i:i + span]]))
        spans.append((L, L + span))
    return torch.stack(seqs), spans


def text_batch(tok, text, L, n):
    ids = tok(text[:200000], return_tensors="pt").input_ids[0]
    seqs = []
    for k in range(n):
        s = k * L
        if s + L + 1 > len(ids):
            break
        seqs.append(ids[s:s + L + 1])
    if not seqs:
        raise SystemExit("text too short for --L; lower --L or provide more text")
    return torch.stack(seqs), [(L, L)] * len(seqs)


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a_lam = torch.nn.Parameter(torch.tensor(0.0))
        self.a_temp = torch.nn.Parameter(torch.tensor(0.0))

    @property
    def lam(self):
        return torch.sigmoid(self.a_lam)

    @property
    def temp(self):
        return torch.exp(self.a_temp)


def run_sequence(ids, span_region, lm, layer, center, p, tau, C, policy, ad,
                 mode, dev, need_grad):
    logits, z, logp = base_forward(ids, lm, layer, center)
    L, V = logits.shape
    mem = H.HopMem(p, z.shape[1], C=C, tau=tau, dtype=torch.float64,
                   device=dev, policy=policy)
    ln_tau = math.log(tau if tau is not None else 1.0)
    lam = ad.lam if ad is not None else torch.tensor(0.5)
    temp = ad.temp if ad is not None else torch.tensor(1.0)
    tot = torch.zeros((), device=dev, dtype=torch.float64)
    tot_sp = torch.zeros((), device=dev, dtype=torch.float64)
    n = n_sp = commits = nq = 0
    lo, hi = span_region
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for t in range(L - 1):
            tgt = int(ids[t + 1])
            base_p = logp[t].exp()
            p_final = base_p
            if mode != "base" and mem.atoms:
                nq += 1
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
                if mode == "forced":
                    g = torch.ones((), device=dev, dtype=torch.float64)
                else:
                    g = torch.sigmoid(torch.as_tensor(gap - ln_tau, device=dev,
                                                      dtype=torch.float64))
                    commits += int(gap > ln_tau)
                lam_eff = lam * g
                p_final = (1 - lam_eff) * base_p + lam_eff * pm
            loss = -torch.log(p_final[tgt].clamp_min(1e-12))
            tot = tot + loss
            n += 1
            if lo <= t + 1 < hi:
                tot_sp = tot_sp + loss
                n_sp += 1
            s = float(-logp[t, tgt])
            mem.write(z[t], s, float(t), prov=t)
    return tot, n, tot_sp, n_sp, commits, nq


def evaluate(seqs, spans, lm, layer, center, p, tau, C, policy, ad, dev, tag):
    res = {}
    for mode in ("base", "hopmem", "forced"):
        tot = tot_sp = 0.0
        n = n_sp = commits = nq = 0
        for ids, sp in zip(seqs, spans):
            ids = ids.to(dev)
            a, b, c, d, cm, q = run_sequence(ids, sp, lm, layer, center, p, tau, C,
                                             policy, ad, mode, dev, need_grad=False)
            tot += float(a); n += b; tot_sp += float(c); n_sp += d
            commits += cm; nq += q
        ppl = math.exp(tot / max(n, 1))
        ppl_sp = math.exp(tot_sp / max(n_sp, 1)) if n_sp else float("nan")
        res[mode] = (ppl, ppl_sp)
        extra = f"  commit {commits/max(nq,1):.3f}" if mode == "hopmem" else ""
        print(f"   [{tag}] {mode:7s} ppl {ppl:8.3f}  copied-span ppl {ppl_sp:8.3f}{extra}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--center", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--legacy_center", action="store_true", help="whole-sequence mean centering (reproduces pre-fix numbers)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--policy", choices=list(H.POLICIES), default=H.DEFAULT_POLICY)
    ap.add_argument("--task", choices=["copy", "text"], default="copy")
    ap.add_argument("--text", default=None)
    ap.add_argument("--url", default=GUTENBERG_URL)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--span", type=int, default=8)
    ap.add_argument("--vlo", type=int, default=1000)
    ap.add_argument("--vhi", type=int, default=5000)
    ap.add_argument("--n_train", type=int, default=128)
    ap.add_argument("--n_eval", type=int, default=128)
    ap.add_argument("--train_steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--no_train", action="store_true")
    ap.add_argument("--sweep_C", type=int, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--omega", type=float, default=0.01047)
    ap.add_argument("--Gamma", type=float, default=0.1811)
    ap.add_argument("--eps_bar", type=float, default=0.00068)
    ap.add_argument("--beta", type=float, default=20.70)
    ap.add_argument("--kappa", type=float, default=-17.41)
    ap.add_argument("--tau", type=float, default=0.6703)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    globals()["LEGACY_CENTER"] = a.legacy_center

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed + 1)
    tok, lm = load_base(a.model, dev)
    if a.ckpt:
        p, tau, cfg = H.load_checkpoint(a.ckpt, dev); p = p.double()
        tau = tau if tau is not None else a.tau
    else:
        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,
                     beta=a.beta, kappa=a.kappa, dtype=torch.float64).to(dev)
        tau = a.tau
    for prm in p.parameters():
        prm.requires_grad_(False)

    if a.task == "copy":
        tr, tr_sp = copy_batch(a.n_train, a.L, a.span, a.vlo, a.vhi, gen)
        ev, ev_sp = copy_batch(a.n_eval, a.L, a.span, a.vlo, a.vhi, gen)
    else:
        text = fetch_text(a.text, a.url)
        seqs, sps = text_batch(tok, text, a.L, a.n_eval)
        if len(seqs) < 4:
            raise SystemExit("text task needs >= 4 sequences for a disjoint train/eval split; provide a longer --text or lower --L")
        half = len(seqs) // 2
        tr, tr_sp = seqs[:half], sps[:half]
        ev, ev_sp = seqs[half:], sps[half:]
        if len(ev) < 16:
            print(f"WARNING: only {len(ev)} held-out evaluation sequences; real-text perplexity is not a reliable measurement (report item 5).")
    print(f"task={a.task} base={a.model} layer={a.layer} C={a.C} "
          f"train={len(tr)} eval={len(ev)} beta={float(p.beta):.2f} tau={tau:.4g}")

    ad = Adapter().to(dev)
    print("\nBEFORE (untrained adapter, lam=0.5)")
    evaluate(ev, ev_sp, lm, a.layer, a.center, p, tau, a.C, a.policy, ad, dev, "init")

    if not a.no_train and a.train_steps > 0:
        opt = torch.optim.Adam(ad.parameters(), lr=a.lr)
        print(f"\nTRAIN adapter ({a.train_steps} steps, lam + temp only)")
        for it in range(a.train_steps):
            k = int(torch.randint(0, len(tr), (1,), generator=gen).item())
            ids = tr[k].to(dev)
            tot, n, _, _, _, _ = run_sequence(ids, tr_sp[k], lm, a.layer, a.center,
                                              p, tau, a.C, a.policy, ad, "hopmem",
                                              dev, need_grad=True)
            loss = tot / max(n, 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ad.parameters(), 5.0)
            opt.step()
            if it % max(1, a.train_steps // 8) == 0:
                print(f"   step {it:4d} ce {float(loss.detach()):.4f} "
                      f"lam={float(ad.lam.detach()):.3f} temp={float(ad.temp.detach()):.3f}")

    print("\nAFTER (held-out)")
    res = evaluate(ev, ev_sp, lm, a.layer, a.center, p, tau, a.C, a.policy, ad, dev, "eval")
    b, h = res["base"][0], res["hopmem"][0]
    print(f"\nVERDICT: perplexity base {b:.3f} -> +HopMem {h:.3f} "
          f"({100*(b-h)/b:+.1f}%); copied-span {res['base'][1]:.3f} -> {res['hopmem'][1]:.3f}")
    if h < b:
        print("   PERPLEXITY BENEFIT MEASURED. Replicate on a second seed/device and on")
        print("   real text before promoting spec 23.8 to MEASURED.")
    else:
        print("   no benefit on this pool: the gate/coverage or importance alignment")
        print("   is the lever (see the Gamma re-fit result).")

    if a.sweep_C:
        print("\nCOVERAGE / COMMITABILITY SWEEP (gated)")
        for C in a.sweep_C:
            tot = 0.0; n = commits = nq = 0
            for ids, sp in zip(ev, ev_sp):
                x, m, _, _, cm, q = run_sequence(ids.to(dev), sp, lm, a.layer, a.center,
                                                 p, tau, C, a.policy, ad, "hopmem",
                                                 dev, need_grad=False)
                tot += float(x); n += m; commits += cm; nq += q
            print(f"   C={C:3d} ppl {math.exp(tot/max(n,1)):8.3f}  commit {commits/max(nq,1):.3f}")

    if a.save:
        torch.save({"adapter": ad.state_dict(), "lam": float(ad.lam.detach()),
                    "temp": float(ad.temp.detach()), "C": a.C, "layer": a.layer,
                    "model": a.model, "tau": tau}, a.save)
        print(f"   saved adapter {a.save}")


if __name__ == "__main__":
    main()