import gdb

for fi in range(5, 8):
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        break
    f = gdb.selected_frame()
    fn = str(f.function() or "")
    if "tensor_set" in fn:
        for nm in ["tensor", "buf", "offset", "size"]:
            try:
                print("F%d %s = %s" % (fi, nm, f.read_var(nm)))
            except Exception as e:
                print("F%d %s err %s" % (fi, nm, str(e)[:60]))
        try:
            t = f.read_var("tensor").dereference()
            print("TENSOR name=%s buffer=%s data=%s view_src=%s nbytes=%s" % (
                t["name"], t["buffer"], t["data"], t["view_src"],
                gdb.parse_and_eval("ggml_nbytes(tensor)")))
        except Exception as e:
            print("tensor err", str(e)[:150])
        break
