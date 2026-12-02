#!/usr/bin/env python
# fix2.py -- repair the two files the first pass could not finish:
#   (1) hopmem_demo.py: HELPERS landed between @torch.no_grad() and def main() -> SyntaxError.
#       Restore pristine from .bak and re-apply demo edits with a safe anchor.
#   (2) hopmem.py: the ward branch is `elif self.policy == "ward":` in v2.3.2 (not `if`),
#       so the first pattern missed. Insert the fallback by matching the unique ward line.
import os, re, py_compile

HELPERS = """BETA_REF, KAPPA_REF = 20.70, -17.41

def _fresh_logdose(omega, eps_bar, s=1.0):
    a = -math.expm1(-omega * max(s, 0.0))
    return math.log(max(a * (1 - eps_bar * (1 - a)), 1e-30))

def gate_cosine(beta, kappa, tau, ell):
    return (math.log(tau) + beta + kappa - ell) / beta

def rescale_kappa(beta_new, omega, eps_bar, tau, beta_ref=BETA_REF, kappa_ref=KAPPA_REF):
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

# ---------- (1) hopmem_demo.py ----------
demo = "hopmem_demo.py"
bak = demo + ".bak"
base = bak if os.path.exists(bak) else demo
src = open(base, encoding="utf-8").read()
if "BETA_REF" in src and base == demo:
    # current file already has a (possibly broken) HELPERS block; strip it and start clean
    src = re.sub(r"BETA_REF, KAPPA_REF = 20\.70, -17\.41\n.*?return beta, kappa\n\n",
                 "", src, flags=re.S)
edits = [
 ('    ap.add_argument("--beta", type=float, default=20.70,\n                    help="readout sharpness; ALSO sets the merge window (lower = merges more)")\n    ap.add_argument("--kappa", type=float, default=-17.41)',
  '    ap.add_argument("--beta", type=float, default=None,\n                    help="readout sharpness; ALSO sets the merge window (lower = merges more)")\n    ap.add_argument("--kappa", type=float, default=None)\n    ap.add_argument("--keep_kappa", action="store_true", help="do not auto-rescale kappa when --beta changes")'),
 ("import hopmem as H", "import hopmem as H\n\n" + HELPERS),
 ('    else:\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=a.beta, kappa=a.kappa, dtype=dt).to(dev)\n        tau, N = a.tau, 20',
  '    else:\n        beta, kappa = resolve_beta_kappa(a)\n        p = H.Params(omega=a.omega, Gamma=a.Gamma, eps_bar=a.eps_bar,\n                     beta=beta, kappa=kappa, dtype=dt).to(dev)\n        tau, N = a.tau, 20'),
 ('def split_sentences(text, min_words=4):\n    text = re.sub(r"\\s+", " ", text)\n    return [s.strip() for s in H._SENT.split(text)\n            if len(s.strip().split()) >= min_words]',
  DEMO_SPLIT),
]
for old, new in edits:
    if new in src:
        continue
    assert old in src, "demo pattern missing: " + old[:60]
    src = src.replace(old, new, 1)
open(demo, "w", encoding="utf-8").write(src)
py_compile.compile(demo, doraise=True)
print("[FIXED] hopmem_demo.py (HELPERS moved above the decorator; compiles)")

# ---------- (2) hopmem.py ward fallback ----------
hm = "hopmem.py"
s = open(hm, encoding="utf-8").read()
if "torch.where(valid, logD.new_tensor(0.0), logD))" in s:
    print("[ALREADY] hopmem.py ward fallback present")
else:
    pat = re.compile(r"^([ \t]*)logD, _ = ward_log_cost\(la\[None\], self\.G\[None\], alive, self\.eps_r\)[ \t]*$", re.M)
    m = pat.search(s)
    assert m, "hopmem.py: unique ward line not found -- send the file"
    ind = m.group(1)
    ins = (m.group(0) + "\n" + ind + "logD = torch.where(torch.isfinite(logD), logD,\n"
           + ind + " " * 19 + "torch.where(valid, logD.new_tensor(0.0), logD))")
    s = s[:m.start()] + ins + s[m.end():]
    open(hm, "w", encoding="utf-8").write(s)
    py_compile.compile(hm, doraise=True)
    print("[FIXED] hopmem.py ward fallback (no self-merge; compiles)")
print("Done. Re-run: python hopmem.py selftest")
