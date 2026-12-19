import gdb

# Stop at the assert, then find WHICH tensor: ggml_backend_tensor_set asserts
# buf==NULL. The abort message prints first; at that point the calling frame
# holds the tensor argument. Break on the assert line.
gdb.execute("break ggml-backend.cpp:478")
gdb.execute("continue")
f = gdb.selected_frame()
try:
    t = f.read_var("tensor").dereference()
    print("TENSOR name=%s type=%s buffer=%s data=%s view_src=%s" % (
        t["name"], t["type"], t["buffer"], t["data"], t["view_src"]))
    gdb.execute("bt 6")
except Exception as e:
    print("var err", str(e)[:120])
    gdb.execute("info locals")
    gdb.execute("bt 4")
