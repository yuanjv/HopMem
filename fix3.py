import py_compile
p = "hopmem_lm_train.py"
s = open(p, encoding="utf-8").read()
old = ('    if path and os.path.exists(path):\n'
       '        existing = open(path, encoding="utf-8").read()\n'
       '        if len(existing) >= 20000:\n'
       '            return existing\n'
       '        print(f"WARNING: {path} is only {len(existing)} chars (stub); fetching full text instead.")')
new = ('    if path and os.path.exists(path):\n'
       '        txt = open(path, encoding="utf-8").read()\n'
       '        if len(txt) < 20000:\n'
       '            print(f"WARNING: {path} is only {len(txt)} chars; using it as given (short text = noisy ppl).")\n'
       '        return txt')
assert old in s, "pattern not found -- send me fetch_text"
open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
py_compile.compile(p, doraise=True)
print("[FIXED] fetch_text now always honours an explicit --text file")
