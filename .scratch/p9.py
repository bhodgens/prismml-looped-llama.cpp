import gdb

gdb.execute("frame 2")
f = gdb.selected_frame()
for nm in ["rows", "C", "G", "p_page0", "p0", "p1", "n_sink", "cap", "ROW",
           "D", "cap16", "tk16", "tv16", "tk_step", "tv_step", "slot", "lo", "hi"]:
    try:
        v = f.read_var(nm)
        try:
            print(nm, "=", int(v))
        except Exception:
            try:
                print(nm, "=", hex(int(v.cast(gdb.lookup_type("unsigned long")))))
            except Exception:
                print(nm, "=", v)
    except Exception as e:
        print(nm, "err", e)
