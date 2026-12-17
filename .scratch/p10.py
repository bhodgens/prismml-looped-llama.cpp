import gdb

# walk all frames and print whatever vars exist in kvq-related frames
for fi in range(6):
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        continue
    f = gdb.selected_frame()
    name = f.name() or "?"
    if "publish" not in name and "tile" not in name:
        continue
    print("FRAME %d: %s" % (fi, name))
    b = f.block()
    seen = set()
    while b:
        try:
            syms = list(b)
        except Exception:
            syms = []
        for s in syms:
            if s.name in seen or not s.is_variable:
                continue
            seen.add(s.name)
            try:
                v = s.value(f)
                print("  %s = %s" % (s.name, v))
            except Exception:
                pass
        b = b.superblock
