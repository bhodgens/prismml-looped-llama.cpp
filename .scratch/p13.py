import gdb

f = gdb.selected_frame()

def find_sym(name):
    blk = gdb.block_for_pc(f.pc())
    while blk:
        try:
            for s in blk:
                if s.name == name:
                    return s
        except Exception:
            pass
        blk = blk.superblock
    return None

for nm in ["this", "pub_c0", "n_crow", "pub_bound", "n_sink", "cap", "ROW", "D",
           "G", "cap16", "tk16_nb2", "tv16_nb2", "ci", "page", "tk16_all", "tv16_all"]:
    s = find_sym(nm)
    if s is None:
        print(nm, "<none>")
        continue
    try:
        print(nm, "=", s.value(f))
    except Exception as e:
        print(nm, "val err", str(e)[:80])

# this-> tiles_stage / stage helpers
try:
    t = gdb.parse_and_eval("this")
    store = t.dereference()
    print("tiles_stage =", store["tiles_stage"])
    print("tk16_all->data =", store["tk16_all"]["data"])
    print("tk16_all nbytes =", gdb.parse_and_eval("ggml_nbytes(this->tk16_all)"))
except Exception as e:
    print("this err", str(e)[:120])
