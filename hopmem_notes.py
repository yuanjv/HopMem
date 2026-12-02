#!/usr/bin/env python
"""hopmem_notes.py -- bounded, auditable note taker (see repo README 2.1 / 19.5).

    python hopmem_notes.py add "Call the landlord about the lease on Friday."
    python hopmem_notes.py add --file notes.md --lines
    python hopmem_notes.py add --stdin --salience 2.0
    python hopmem_notes.py ask "what did I decide about the lease" --topk 3
    python hopmem_notes.py ask "..." --json
    python hopmem_notes.py list --ideas 10
    python hopmem_notes.py audit
    python hopmem_notes.py reset --yes

The notebook (texts + embeddings) lives on disk in --db (default notes.pt). The
ASSOCIATIVE MEMORY is bounded: at most C notes foregrounded; near-duplicate notes merge
(dose doubles, provenance unions); the rest are evicted by the canonical policy (spec
4.5). Evicted notes stay on disk but are no longer retrievable through memory -- `audit`
shows what was forgotten and the ledger in nats.

Honest limits (spec 19.5): resolution is ANGULAR, not semantic. Verbatim/near-verbatim
notes merge and survive; a loose paraphrase (cos ~ 0.84 at beta=20.7) is a different idea
and may be evicted. Lower --beta at creation widens the merge window.

Time: --dt is time per note (default 1.0 -> recency prior at the learned Gamma). --dt 0
disables decay (pure salience; the document-mode trap, spec 10). Importance: uniform
(default; equal dose so verbatim repeats merge and double), novelty (1 - max cos to
earlier notes), length, or --salience to override.

Embeddings: sentence-transformers/all-MiniLM-L6-v2 by default (d=384, matches the learned
law). --embed hash gives a deterministic offline fallback (word n-gram hashing); geometry
then differs from MiniLM and only near-verbatim dedup is meaningful.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

import hopmem as H

DB_DEFAULT = "notes.pt"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_ENC = {}


def encode(sents, model, kind):
    if kind == "hash":
        return torch.stack([_hash_embed(s) for s in sents])
    if model not in _ENC:
        from sentence_transformers import SentenceTransformer
        _ENC[model] = SentenceTransformer(model)
    Z = _ENC[model].encode(sents, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    return torch.from_numpy(Z).float()


def _hash_embed(s, d=384):
    v = torch.zeros(d, dtype=torch.float64)
    toks = "".join(c if c.isalnum() else " " for c in s.lower()).split()
    for g in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
        v[int.from_bytes(hashlib.md5(g.encode()).digest()[:8], "little") % d] += 1.0
    n = float(v.norm())
    return v / n if n > 0 else v


def pick_embed(a):
    if a.embed == "hash":
        return "hash", a.model
    try:
        import sentence_transformers  # noqa: F401
        return "minilm", a.model
    except ImportError:
        if a.embed == "minilm":
            raise SystemExit("--embed minilm requires: pip install sentence-transformers")
        print("WARNING: sentence-transformers missing; using --embed hash (near-verbatim dedup only).",
              file=sys.stderr)
        return "hash", a.model


def novelty(Zall, z):
    # FIX: compare the NEW vector z against prior embeddings; do not index Zall[i]
    # (the new note has not been appended yet -> IndexError on the second add).
    if not Zall:
        return 1.0
    Zp = torch.stack(Zall)
    return float((1.0 - (Zp @ z).max()).clamp(0.0, 2.0)) + 1e-3


def save_db(path, mem, notes, Zall, a, p, tau, embed_kind):
    ck = {"fmt": 1, "d": mem.d, "C": mem.C, "policy": mem.policy, "model": a.model,
          "embed": embed_kind, "dt": a.dt, "t": mem.t, "S": mem.S,
          "tau": tau, "read": p.read, "diffusion": p.diffusion,
          "pure_writes": p.pure_writes, "params": p.state_dict(),
          "notes": notes, "Z": [z.tolist() for z in Zall],
          "destroyed": sorted(mem.destroyed),
          "atoms": [{"z": at["z"].tolist(), "la": at["la"], "Lam": at["Lam"],
                     "prov": sorted(at["prov"])} for at in mem.atoms],
          "stats": {"sum_delta": mem.sum_delta, "n_fuse": mem.n_fuse,
                    "n_evict": mem.n_evict, "n_dead": mem.n_dead,
                    "dead_mass": mem.dead_mass, "agree_debit": mem.agree_debit}}
    torch.save(ck, path)


def load_db(path, device="cpu"):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location="cpu")
    dt64 = torch.float64
    p = H.Params(read=ck["read"], diffusion=ck["diffusion"],
                 pure_writes=ck["pure_writes"], dtype=dt64)
    p.load_state_dict(ck["params"]); p = p.to(device)
    for prm in p.parameters():
        prm.requires_grad_(False)
    mem = H.HopMem(p, ck["d"], C=ck["C"], tau=ck["tau"], dtype=dt64,
                   device=device, policy=ck["policy"])
    mem.atoms = [{"z": torch.tensor(at["z"], dtype=dt64, device=device),
                  "la": float(at["la"]), "Lam": float(at["Lam"]),
                  "prov": frozenset(at["prov"])} for at in ck["atoms"]]
    mem.S, mem.t = float(ck["S"]), float(ck["t"])
    mem.destroyed = set(ck["destroyed"])
    for k, v in ck["stats"].items():
        setattr(mem, k, v)
    mem._rebuild_gram()
    return mem, ck["notes"], [torch.tensor(z, dtype=dt64, device=device) for z in ck["Z"]], ck, p


BETA_REF, KAPPA_REF = 20.70, -17.41

def _fresh_logdose(omega, eps_bar, s=1.0):
    a = -math.expm1(-omega * max(s, 0.0))
    return math.log(max(a * (1 - eps_bar * (1 - a)), 1e-30))

def gate_cosine(beta, kappa, tau, ell):
    # Commit-boundary cosine for a fresh atom of log-dose ell.
    return (math.log(tau) + beta + kappa - ell) / beta

def rescale_kappa(beta_new, omega, eps_bar, tau, beta_ref=BETA_REF, kappa_ref=KAPPA_REF):
    # Preserve the shipped gate-boundary cosine when beta changes (beta/kappa trap).
    ell = _fresh_logdose(omega, eps_bar)
    cos_c = gate_cosine(beta_ref, kappa_ref, tau, ell)
    return kappa_ref + (beta_new - beta_ref) * (cos_c - 1.0)

def resolve_beta_kappa(a):
    beta = a.beta if a.beta is not None else BETA_REF
    if a.kappa is not None:
        kappa = a.kappa
    elif getattr(a, "keep_kappa", False) or a.beta is None:
        kappa = KAPPA_REF
    else:
        kappa = rescale_kappa(beta, a.omega, a.eps_bar, a.tau)
    return beta, kappa

def new_db(a, device):
    kind, model = pick_embed(a)
    dt64 = torch.float64
    if a.ckpt:
        p, tau, cfg = H.load_checkpoint(a.ckpt, device); p = p.double()
        tau = tau if tau is not None else a.tau
    else:
        beta, kappa = resolve_beta_kappa(a)
        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,
                     beta=beta, kappa=kappa, dtype=dt64).to(device)
        tau = a.tau
    for prm in p.parameters():
        prm.requires_grad_(False)
    mem = H.HopMem(p, 384, C=a.C, tau=tau, dtype=dt64, device=device, policy=a.policy)
    return mem, [], [], p, tau, kind


def note_lines(text, min_words):
    # One note per non-empty line; skip Markdown headings; strip only bullet or
    # 1./1) markers (never leading numerals of the content); split sentences per line.
    import re
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ln = re.sub(r"^[-*+>]\s+", "", ln)
        ln = re.sub(r"^\d+[.)]\s+", "", ln)
        ln = ln.strip()
        if not ln:
            continue
        for s in H._SENT.split(ln):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out

def split_notes(text, lines_mode, min_words):
    import re
    if lines_mode:
        return note_lines(text, min_words)
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ln = re.sub(r"\s+", " ", ln)
        for s in H._SENT.split(ln):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out



@torch.no_grad()
def cmd_add(a, device):
    if os.path.exists(a.db):
        mem, notes, Zall, ck, p = load_db(a.db, device)
        tau, kind = ck["tau"], ck["embed"]; a.dt = ck["dt"]; a.model = ck["model"]
    else:
        mem, notes, Zall, p, tau, kind = new_db(a, device)
    raw = a.text if a.text else (open(a.file, encoding="utf-8").read() if a.file
                                 else (sys.stdin.read() if a.stdin else None))
    if raw is None:
        print("nothing to add: give TEXT, --file, or --stdin"); return
    new = split_notes(raw, a.lines, a.min_words)
    if not new:
        print("no notes parsed (min_words=%d)" % a.min_words); return
    Znew = encode(new, a.model, kind).to(dtype=torch.float64, device=device)
    if Znew.shape[1] != mem.d:
        print(f"embedding dim {Znew.shape[1]} != db dim {mem.d}"); return
    for k, note in enumerate(new):
        i = len(notes)
        z = F.normalize(Znew[k], dim=-1)
        if a.salience is not None:
            s = a.salience
        elif a.importance == "length":
            s = math.log(1.0 + len(note.split()))
        elif a.importance == "novelty":
            s = novelty(Zall, z)
        else:                      # uniform
            s = 1.0
        f0, e0 = mem.n_fuse, mem.n_evict
        mem.write(z, s, mem.t + a.dt, prov=i)
        notes.append(note); Zall.append(z)
        ev = (["MERGE"] if mem.n_fuse > f0 else []) + (["EVICT"] if mem.n_evict > e0 else [])
        print(f"  [{i:3d}] s={s:.3f} atoms={len(mem.atoms)}" + ("  " + "+".join(ev) if ev else "")
              + f'  "{note[:70]}"')
    save_db(a.db, mem, notes, Zall, a, p, tau, kind)
    print(f"saved {a.db}: {len(notes)} notes on disk, {len(mem.atoms)} foregrounded, "
          f"{len(mem.destroyed)} evicted; ledger {mem.sum_delta:.4f} nats")


@torch.no_grad()
def cmd_ask(a, device):
    if not os.path.exists(a.db):
        print("no notebook yet; run `add` first"); return
    mem, notes, Zall, ck, p = load_db(a.db, device)
    tau, kind, dt = ck["tau"], ck["embed"], ck["dt"]
    mem._advance(mem.t + max(dt, 1e-9))
    q = F.normalize(encode([a.query], ck["model"], kind)[0].to(
        dtype=torch.float64, device=device), dim=-1)[None]
    out = {"query": a.query, "commit": False, "gap": None, "ln_tau": math.log(tau), "answers": []}
    if mem.atoms:
        Z, la = mem.Zs[None], mem.log_alpha[None]
        lg = H.gibbs_logits(Z, la, q, p)
        gap = float((lg[0, :Z.shape[1]] - lg[0, Z.shape[1]]).max())
        out["gap"] = gap
        if gap > math.log(tau):
            out["commit"] = True
            u = H.read(Z, la, q, p, a.N)[0]
            sims = mem.Zs @ u
            for rank, k in enumerate(sims.argsort(descending=True)[:a.topk]):
                k = int(k); at = mem.atoms[k]; blk = sorted(at["prov"])
                rep = blk[int((torch.stack([Zall[j] for j in blk]) @ at["z"]).argmax())]
                out["answers"].append({"rank": rank + 1, "note": rep, "text": notes[rep],
                    "cos": float(sims[k]), "dose": math.exp(at["la"]),
                    "retained": math.exp(-at["Lam"]),
                    "covers": [{"note": j, "text": notes[j]} for j in blk if j != rep]})
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=2)); return
    print(f'Q: "{a.query}"')
    if not mem.atoms:
        print("   memory empty -> ABSTAIN"); return
    print(f'   gate {"COMMIT" if out["commit"] else "ABSTAIN"}   gap {out["gap"]:+.3f}   ln tau {math.log(tau):+.3f}')
    if not out["commit"]:
        print("   -> nothing close enough; no note emitted (abstention is a feature)"); return
    for ans in out["answers"]:
        print(f'   answer #{ans["rank"]}  cos {ans["cos"]:.3f}  dose {ans["dose"]:.4f}  retained {ans["retained"]:.3f}')
        print(f'      [{ans["note"]}] "{ans["text"]}"')
        for c in ans["covers"]:
            print(f'        + [{c["note"]}] "{c["text"]}"')


@torch.no_grad()
def cmd_list(a, device):
    mem, notes, Zall, ck, p = load_db(a.db, device)
    order = sorted(range(len(mem.atoms)), key=lambda k: -mem.atoms[k]["la"])
    print(f"WHAT THE BOUNDED MEMORY KEEPS  (top {min(a.ideas, len(order))} by dose, C={mem.C}, beta={float(p.beta):.2f})")
    for rank, k in enumerate(order[:a.ideas]):
        at = mem.atoms[k]; blk = sorted(at["prov"])
        rep = blk[int((torch.stack([Zall[j] for j in blk]) @ at["z"]).argmax())]
        print(f'\n idea {rank+1}  dose {math.exp(at["la"]):.4f}  retained {math.exp(-at["Lam"]):.3f}  covers {len(blk)}')
        print(f'    [{rep}] "{notes[rep]}"')
        for j in blk:
            if j != rep:
                print(f'      + [{j}] "{notes[j]}"')


@torch.no_grad()
def cmd_audit(a, device):
    mem, notes, Zall, ck, p = load_db(a.db, device)
    beta = float(p.beta)
    th_star = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - math.log(2.0) / beta)))
    covered = sum(len(at["prov"]) for at in mem.atoms)
    agree = f"{mem.agree_debit}/{mem.n_fuse}" if mem.n_fuse else "n/a (no merges)"
    print(f"notebook: {len(notes)} notes on disk; memory: {len(mem.atoms)} atoms covering {covered}; "
          f"{len(mem.destroyed)} evicted; S={mem.S:.4f}")
    print(f"compression: {mem.n_fuse} merge / {mem.n_evict} evict / {mem.n_dead} gate-dead; "
          f"ledger {mem.sum_delta:.4f} nats; agree-debit {agree}")
    print(f"geometry: beta={beta:.2f} -> gate needs cos>={1.0-1.0/beta:.3f}; debit-merge needs cos>={math.cos(th_star):.3f}")
    print(f"law: omega={float(p.omega):.5f} Gamma={float(p.Gamma):.4f} eps_bar={float(p.eps_bar):.5f}; dt={ck['dt']}; tau={ck['tau']:.4g}")
    if mem.destroyed:
        print(f"\nWHAT IT FORGOT ({len(mem.destroyed)} notes evicted; still on disk):")
        for j in sorted(mem.destroyed):
            print(f'  [{j}] "{notes[j]}"')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["add", "ask", "list", "audit", "reset"])
    ap.add_argument("text", nargs="?", default=None)
    ap.add_argument("--db", default=DB_DEFAULT); ap.add_argument("--file"); ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--lines", action="store_true"); ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--salience", type=float, default=None)
    ap.add_argument("--importance", choices=["novelty", "uniform", "length"], default="uniform")
    ap.add_argument("--query"); ap.add_argument("--topk", type=int, default=2); ap.add_argument("--ideas", type=int, default=8)
    ap.add_argument("--json", action="store_true"); ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--C", type=int, default=16); ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--policy", choices=list(H.POLICIES), default=H.DEFAULT_POLICY); ap.add_argument("--ckpt")
    ap.add_argument("--model", default=MINILM); ap.add_argument("--embed", choices=["auto", "minilm", "hash"], default="auto")
    ap.add_argument("--omega", type=float, default=0.01047); ap.add_argument("--Gamma", type=float, default=0.1811)
    ap.add_argument("--eps_bar", type=float, default=0.00068); ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--kappa", type=float, default=None); ap.add_argument("--tau", type=float, default=0.6703)
    ap.add_argument("--keep_kappa", action="store_true", help="do not auto-rescale kappa when --beta changes")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.cmd == "ask" and not a.query:
        a.query = a.text
        if not a.query:
            print("ask needs a query"); return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "reset":
        if os.path.exists(a.db) and (a.yes or input(f"delete {a.db}? [y/N] ") == "y"):
            os.remove(a.db); print(f"deleted {a.db}")
        return
    if a.cmd == "add":
        cmd_add(a, device)
    elif a.cmd == "ask":
        cmd_ask(a, device)
    elif a.cmd in ("list", "audit"):
        if not os.path.exists(a.db):
            print("no notebook yet; run `add` first"); return
        (cmd_list if a.cmd == "list" else cmd_audit)(a, device)


if __name__ == "__main__":
    main()