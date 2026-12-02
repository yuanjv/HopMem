#!/usr/bin/env python
# apply_fixes.py -- apply the audited HopMem fixes in place (items 1-8 + extras).
# Usage:  python apply_fixes.py [--repo DIR] [--dry-run]
import argparse, os, py_compile, shutil

HELPERS = """BETA_REF, KAPPA_REF = 20.70, -17.41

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

"""

NOTE_LINES = """def note_lines(text, min_words):
    # One note per non-empty line; skip Markdown headings; strip only bullet or
    # 1./1) markers (never leading numerals of the content); split sentences per line.
    import re
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ln = re.sub(r"^[-*+>]\\s+", "", ln)
        ln = re.sub(r"^\\d+[.)]\\s+", "", ln)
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
        ln = re.sub(r"\\s+", " ", ln)
        for s in H._SENT.split(ln):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out
"""

DEMO_SPLIT = """def split_sentences(text, min_words=4):
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ln = re.sub(r"\\s+", " ", ln)
        for s in H._SENT.split(ln):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out
"""

LM_CENTER = """import hopmem as H

LEGACY_CENTER = False

def _center(h):
    if LEGACY_CENTER:
        return h - h.mean(0, keepdim=True)
    csum = h.cumsum(0)
    cnt = torch.arange(1, h.shape[0] + 1, device=h.device, dtype=h.dtype)[:, None]
    return h - csum / cnt
"""

EDITS = [
 ("hopmem_notes.py",
  '    ap.add_argument("--importance", choices=["novelty", "uniform", "length"], default="novelty")',
  '    ap.add_argument("--importance", choices=["novelty", "uniform", "length"], default="uniform")', 1, True),
 ("hopmem_notes.py",
  'Importance: novelty\n(default; 1 - max cos to earlier notes), uniform, length, or --salience to override.',
  'Importance: uniform\n(default; equal dose so verbatim repeats merge and double), novelty (1 - max cos to\nearlier notes), length, or --salience to override.', 1, False),
 ("hopmem_notes.py",
  '    ap.add_argument("--eps_bar", type=float, default=0.00068); ap.add_argument("--beta", type=float, default=20.70)\n    ap.add_argument("--kappa", type=float, default=-17.41); ap.add_argument("--tau", type=float, default=0.6703)',
  '    ap.add_argument("--eps_bar", type=float, default=0.00068); ap.add_argument("--beta", type=float, default=None)\n    ap.add_argument("--kappa", type=float, default=None); ap.add_argument("--tau", type=float, default=0.6703)\n    ap.add_argument("--keep_kappa", action="store_true", help="do not auto-rescale kappa when --beta changes")', 1, True),
 ("hopmem_notes.py", "def new_db(a, device):", HELPERS + "def new_db(a, device):", 1, True),
 ("hopmem_notes.py",
  '    else:\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=a.beta, kappa=a.kappa, dtype=dt64).to(device)\n        tau = a.tau',
  '    else:\n        beta, kappa = resolve_beta_kappa(a)\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=beta, kappa=kappa, dtype=dt64).to(device)\n        tau = a.tau', 1, True),
 ("hopmem_notes.py",
  'def split_notes(text, lines_mode, min_words):\n    if lines_mode:\n        out = []\n        for ln in text.splitlines():\n            ln = ln.strip().lstrip("-*#>").strip().lstrip("0123456789.) ").strip()\n            if len(ln.split()) >= min_words:\n                out.append(ln)\n        return out\n    import re\n    text = re.sub(r"\\s+", " ", text)\n    return [s.strip() for s in H._SENT.split(text) if len(s.strip().split()) >= min_words]',
  NOTE_LINES, 1, True),
 ("hopmem_demo.py",
  '    ap.add_argument("--beta", type=float, default=20.70,\n                    help="readout sharpness; ALSO sets the merge window (lower = merges more)")\n    ap.add_argument("--kappa", type=float, default=-17.41)',
  '    ap.add_argument("--beta", type=float, default=None,\n                    help="readout sharpness; ALSO sets the merge window (lower = merges more)")\n    ap.add_argument("--kappa", type=float, default=None)\n    ap.add_argument("--keep_kappa", action="store_true", help="do not auto-rescale kappa when --beta changes")', 1, True),
 ("hopmem_demo.py", "def main():", HELPERS + "def main():", 1, True),
 ("hopmem_demo.py",
  '    else:\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=a.beta, kappa=a.kappa, dtype=dt).to(dev)\n        tau, N = a.tau, 20',
  '    else:\n        beta, kappa = resolve_beta_kappa(a)\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=beta, kappa=kappa, dtype=dt).to(dev)\n        tau, N = a.tau, 20', 1, True),
 ("hopmem_demo.py",
  'def split_sentences(text, min_words=4):\n    text = re.sub(r"\\s+", " ", text)\n    return [s.strip() for s in H._SENT.split(text)\n            if len(s.strip().split()) >= min_words]',
  DEMO_SPLIT, 1, True),
 ("hopmem_lm_train.py",
  '    ap.add_argument("--center", action="store_true", default=True)',
  '    ap.add_argument("--center", action=argparse.BooleanOptionalAction, default=True)\n    ap.add_argument("--legacy_center", action="store_true", help="whole-sequence mean centering (reproduces pre-fix numbers)")', 1, True),
 ("hopmem_lm_train.py", "import hopmem as H", "import hopmem as H\n\nLEGACY_CENTER = False", 1, True),
 ("hopmem_lm_train.py", "    a = ap.parse_args()",
  '    a = ap.parse_args()\n    globals()["LEGACY_CENTER"] = a.legacy_center', 1, True),
 ("hopmem_lm_train.py",
  '    if center:\n        h = h - h.mean(0, keepdim=True)\n    z = F.normalize(h, dim=-1)\n    logp = F.log_softmax(logits, dim=-1)\n    return logits, z, logp',
  '    if center:\n        if LEGACY_CENTER:\n            h = h - h.mean(0, keepdim=True)\n        else:\n            csum = h.cumsum(0)\n            cnt = torch.arange(1, h.shape[0] + 1, device=h.device, dtype=h.dtype)[:, None]\n            h = h - csum / cnt\n    z = F.normalize(h, dim=-1)\n    logp = F.log_softmax(logits, dim=-1)\n    return logits, z, logp', 1, True),
 ("hopmem_lm_train.py",
  '    else:\n        text = fetch_text(a.text, a.url)\n        ev, ev_sp = text_batch(tok, text, a.L, a.n_eval)\n        tr, tr_sp = ev[:max(1, len(ev) // 2)], ev_sp[:max(1, len(ev) // 2)]',
  '    else:\n        text = fetch_text(a.text, a.url)\n        seqs, sps = text_batch(tok, text, a.L, a.n_eval)\n        if len(seqs) < 4:\n            raise SystemExit("text task needs >= 4 sequences for a disjoint train/eval split; provide a longer --text or lower --L")\n        half = len(seqs) // 2\n        tr, tr_sp = seqs[:half], sps[:half]\n        ev, ev_sp = seqs[half:], sps[half:]\n        if len(ev) < 16:\n            print(f"WARNING: only {len(ev)} held-out evaluation sequences; real-text perplexity is not a reliable measurement (report item 5).")', 1, True),
 ("hopmem_lm_train.py",
  '    if path and os.path.exists(path):\n        return open(path, encoding="utf-8").read()',
  '    if path and os.path.exists(path):\n        existing = open(path, encoding="utf-8").read()\n        if len(existing) >= 20000:\n            return existing\n        print(f"WARNING: {path} is only {len(existing)} chars (stub); fetching full text instead.")', 1, True),
 ("hopmem_lm.py", "h - h.mean(0, keepdim=True)", "_center(h)", 0, True),
 ("hopmem_lm.py", "import hopmem as H", LM_CENTER, 1, True),
 ("hopmem_lm.py", '    ap.add_argument("--center", action="store_true")',
  '    ap.add_argument("--center", action="store_true")\n    ap.add_argument("--legacy_center", action="store_true", help="whole-sequence mean centering (pre-fix)")', 1, True),
 ("hopmem_lm.py", "    a = ap.parse_args()",
  '    a = ap.parse_args()\n    globals()["LEGACY_CENTER"] = a.legacy_center', 1, True),
 ("hopmem_lm.py",
  '    kl = float((1 - cosabs(kn, ep["z_t"]))[pres].mean())',
  '    kl = float((1 - cosabs(kn, ep["z_t"]))[pres].mean())\n    ka = float((1 - cosabs(kn, ep["z_t"]))[~pres].mean()) if bool((~pres).any()) else float("nan")', 1, True),
 ("hopmem_lm.py", "{1.0:>9.3f} {kl:>9.4f} {kl:>8.4f}", "{1.0:>9.3f} {kl:>9.4f} {ka:>8.4f}", 1, True),
 ("hopmem.py",
  '                if self.policy == "ward":\n                    logD, _ = ward_log_cost(la[None], self.G[None], alive, self.eps_r)',
  '                if self.policy == "ward":\n                    logD, _ = ward_log_cost(la[None], self.G[None], alive, self.eps_r)\n                    logD = torch.where(torch.isfinite(logD), logD,\n                                       torch.where(valid, logD.new_tensor(0.0), logD))', 1, True),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    backed, touched = set(), {}
    ok = miss = skip = 0
    for fn, old, new, cnt, req in EDITS:
        path = os.path.join(a.repo, fn)
        if not os.path.exists(path):
            print(f"[SKIP] {fn}: file not found"); miss += req; continue
        src = touched.get(fn)
        if src is None:
            src = open(path, encoding="utf-8").read()
        if new in src:
            print(f"[ALREADY] {fn}: fix present"); skip += 1; continue
        if old not in src:
            print(f"[PATTERN-NOT-FOUND] {fn}: {old.splitlines()[0][:60]}..."); miss += req
            continue
        if fn not in backed and not a.dry_run:
            shutil.copy(path, path + ".bak"); backed.add(fn)
        touched[fn] = src.replace(old, new) if cnt == 0 else src.replace(old, new, cnt)
        ok += 1
        print(f"[OK] {fn}: {old.splitlines()[0][:60]}...")
    req_path = os.path.join(a.repo, "requirements.txt")
    if os.path.exists(req_path) and not a.dry_run:
        if "requirements.txt" not in backed:
            shutil.copy(req_path, req_path + ".bak")
        open(req_path, "w").write("torch\nnumpy\nscipy\ndatasets\nsentence-transformers\ntransformers\n")
        print("[OK] requirements.txt: removed invalid index, added scipy")
    if not a.dry_run:
        for fn, src in touched.items():
            open(os.path.join(a.repo, fn), "w", encoding="utf-8").write(src)
        for fn in list(touched) + ["requirements.txt"]:
            p = os.path.join(a.repo, fn)
            if fn.endswith(".py") and os.path.exists(p):
                try:
                    py_compile.compile(p, doraise=True); print(f"[COMPILES] {fn}")
                except py_compile.PyCompileError as e:
                    print(f"[COMPILE-ERROR] {fn}: {e}")
    print(f"\nSummary: {ok} applied, {skip} already-present, {miss} required-missing.")
    print("Backups: <file>.bak. Re-run experiments; --legacy_center reproduces old LM numbers.")
    if miss:
        print("Some required patterns not found -> send those files to re-target the fix.")

if __name__ == "__main__":
    main()
