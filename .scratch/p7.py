import gdb

frame = gdb.selected_frame()

def find_sym(name):
    b = frame.block()
    while b:
        syms = []
        try:
            syms = list(b)
        except Exception:
            syms = []
        for s in syms:
            if s.name == name:
                return s
        b = b.superblock
    return None

for nm in ["ci", "page", "pub_c0", "n_crow", "cap16", "D", "G", "n_sink", "cap",
           "tk16_nb2", "tv16_nb2", "tk16_all", "tv16_all"]:
    s = find_sym(nm)
    if s is None:
        print(nm, "= <not found>")
    else:
        try:
            print(nm, "=", s.value(frame))
        except Exception as e:
            print(nm, "err", e)

try:
    this = frame.read_var("this").dereference()
    ts = this["tiles_stage"]
    print("tiles_stage raw =", ts)
except Exception as e:
    print("this err", e)
