import gdb

gdb.execute("frame 3")
f3 = gdb.selected_frame()
print("f3 function:", f3.function())
b = f3.block()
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
            v = s.value(f3)
            print("  f3 %s = %s" % (s.name, v))
        except Exception:
            pass
    b = b.superblock
