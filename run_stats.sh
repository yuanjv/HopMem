#!/usr/bin/env bash
# run_stats.sh -- collect every number the final report needs, in order.
# Run from the repo root:  bash run_stats.sh
set -u
cd "$(dirname "$0")"
LOG="stats_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

hr() { printf '\n\n==================== %s ====================\n\n' "$1"; }

# ---------------------------------------------------------------- PHASE 0
hr "PHASE 0: selftest (expect 'all 47 passed')"
python hopmem.py selftest

# ---------------------------------------------------------------- PHASE 1
hr "PHASE 1: applied demo (SPEC 19.5)"
python hopmem_demo.py --verbose

# ---------------------------------------------------------------- PHASE 2
hr "PHASE 2: note-taker retention sweep -> Table 3.4"
rm -f wk_*.pt
for C in 4 8 12 16; do for IMP in uniform novelty; do for DT in 0 1; do
  python hopmem_notes.py add --file week.md --lines --C "$C" \
         --importance "$IMP" --dt "$DT" --db "wk_${C}_${IMP}_${DT}.pt"
done; done; done

python tab34.py   # (tab34.py is tracked in the repo)

# ---------------------------------------------------------------- PHASE 3
hr "PHASE 3: note-taker QA + beta/kappa -> Tables 3.5 and 3.6"
python exp_notes.py

# ---------------------------------------------------------------- PHASE 3b
hr "PHASE 3b: checkpoints for the LM phases (causal centering)"
if [ ! -f hopmem_theta.pt ]; then
  echo "ERROR: hopmem_theta.pt (base law checkpoint) is missing; restore it from git."; exit 1
fi
if [ ! -f refit_causal.pt ]; then
  python hopmem_refit.py --ckpt hopmem_theta.pt --center --also_omega --law_steps 300 --save refit_causal.pt
fi
if [ ! -f refit.pt ]; then   # whole-sequence (leaky) centering, only for the pre-fix comparison rows
  python hopmem_refit.py --ckpt hopmem_theta.pt --center --also_omega --law_steps 300 --legacy_center --save refit.pt
fi

# ---------------------------------------------------------------- PHASE 4
hr "PHASE 4: LM copy task (causal x2, legacy x2, C=128 control)"
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --seed 0
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --seed 1
python hopmem_lm_train.py --ckpt refit.pt        --task copy --train_steps 200 --legacy_center --seed 0
python hopmem_lm_train.py --ckpt refit.pt        --task copy --train_steps 200 --legacy_center --seed 1
python hopmem_lm_train.py --ckpt refit_causal.pt --task copy --train_steps 200 --C 128 --seed 0

# ---------------------------------------------------------------- PHASE 5
hr "PHASE 5: LM real text (corpus 1 sweep + corpus 2 replicate)"
python - <<'PY'
import os
from datasets import load_dataset
need = [f for f in ("corpus1.txt","corpus2.txt") if not (os.path.exists(f) and os.path.getsize(f) >= 200000)]
if need:
    ds = load_dataset('sedthh/gutenberg_english', split='train')
    col = next(k for k in ds.column_names if k.lower()=='text')
    for start, out in [(0,'corpus1.txt'),(500,'corpus2.txt')]:
        if out not in need: continue
        parts, total = [], 0
        for i in range(start, len(ds)):
            t = ds[i][col]
            if not isinstance(t,str) or len(t) < 5000: continue
            parts.append(t); total += len(t)
            if total >= 250000: break
        open(out,'w',encoding='utf-8').write("\n\n".join(parts))
        print(out, total, "chars")
else:
    print("corpora already present")
PY
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus1.txt  --n_eval 256 --C 128
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus1.txt  --n_eval 256 --C 32
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus1.txt  --n_eval 256 --C 16
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus1.txt  --n_eval 256 --C 8
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus1.txt  --n_eval 256 --C 32 --policy lightest
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus2.txt --n_eval 256 --C 32
python hopmem_lm_train.py --ckpt refit_causal.pt --task text --text corpus2.txt --n_eval 256 --C 128

# ---------------------------------------------------------------- SUMMARY
hr "DONE -- key verdict lines"
grep -n "VERDICT\|all 47 passed\|=== Table" "$LOG" || true
echo "Full log: $LOG"
