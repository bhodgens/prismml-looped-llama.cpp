import gdb

# break on the abort call inside ggml_backend_tensor_set (no line info for
# ggml-backend.cpp): stop at the assert via the abort symbol, frame 2 is the
# ggml_backend_tensor_set frame.
gdb.execute("break abort")
gdb.execute("continue")
for fi in range(8):
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        break
    f = gdb.selected_frame()
    fn = str(f.function() or "")
    print("F%d %s" % (fi, fn))
    if "tensor_set" in fn:
        try:
            t = f.read_var("tensor").dereference()
            print("TENSOR name=%s buffer=%s data=%s view_src=%s nbytes=%s" % (
                t["name"], t["buffer"], t["data"], t["view_src"],
                gdb.parse_and_eval("ggml_nbytes(&%s)" % t)))
        except Exception as e:
            print("var err", str(e)[:120])
        break
