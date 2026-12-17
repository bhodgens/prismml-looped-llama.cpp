import gdb

# SIGABRT is raised via pthread_kill by assert; use signal-stop catch instead.
# At the SIGABRT stop, unwind manually: frame 3/4 = ggml_backend_tensor_set
for fi in range(10):
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        break
    f = gdb.selected_frame()
    fn = str(f.function() or "")
    print("F%d %s" % (fi, fn[:80]))
    if "tensor_set" in fn:
        try:
            t = f.read_var("tensor").dereference()
            print("TENSOR name=%s buffer=%s data=%s view_src=%s" % (
                t["name"], t["buffer"], t["data"], t["view_src"]))
        except Exception as e:
            print("var err", str(e)[:150])
        break
