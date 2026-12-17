import gdb

gdb.execute("frame 6")
rdi = int(gdb.parse_and_eval("$rdi")) & (2**64-1)
print("F6 rdi = 0x%x" % rdi)
# ggml_tensor: name is a char* at offset 0? No - struct ggml_tensor layout:
# type(4) backend(4)... actually: enum ggml_type (4), pad, ... use ggml.h order:
# struct ggml_tensor { enum ggml_type type; ggml_backend_buffer_t buffer; ...
# Actually field order per ggml.h: type, buffer, ne[4], nb[4], op, op_params,
# flags, grad, graph_next, src[16], perf, view_src, view_src_data, name[64],
# extra, data... NO: data comes after nb. Let me read raw and match: name is
# char[64] inside the struct (not a pointer). Easier: ggml_get_name(ptr) via
# inferiors function call is risky. Just print the address and compare with the
# enable log tk16ptr.
print("compare with enable log tk16ptr")
# read 'data' member via expression evaluation with the type from libllama
try:
    t = gdb.parse_and_eval("((struct ggml_tensor *)%d)->data" % rdi)
    print("data =", t)
except Exception as e:
    print("m1 err", str(e)[:80])
try:
    buf = gdb.parse_and_eval("((struct ggml_tensor *)%d)->buffer" % rdi)
    print("buffer =", buf)
except Exception as e:
    print("m2 err", str(e)[:80])
