import gdb

# frame 6 = ggml_backend_tensor_set (no debug info): read the register holding
# the tensor arg (rdi at entry, but after prologue use the DWARF-less route:
# go to frame 7 with -g1 info and read tk16 there)
gdb.execute("frame 7")
f = gdb.selected_frame()
for nm in ["tk16", "tv16", "stage", "off", "slice", "li"]:
    try:
        v = f.read_var(nm)
        print("F7 %s = %s" % (nm, v))
    except Exception as e:
        print("F7 %s err %s" % (nm, str(e)[:60]))
try:
    tk = f.read_var("tk16").dereference()
    print("TK16 name=%s buffer=%s data=%s view_src=%s" % (tk["name"], tk["buffer"], tk["data"], tk["view_src"]))
    tv = f.read_var("tv16").dereference()
    print("TV16 name=%s buffer=%s data=%s view_src=%s" % (tv["name"], tv["buffer"], tv["data"], tv["view_src"]))
except Exception as e:
    print("deref err", str(e)[:150])
