import gdb

# read the raw args of ggml_backend_tensor_set at the call site (frame 6, no
# debug info). At frame 7 (the caller) just before the call, rdi=tensor.
# frame 6 is inside tensor_set; rdi may be clobbered. Walk to frame 7 and read
# rdi from its callee-cleared state? Instead: disassemble around the call in
# frame 7: the tensor reg was set just before call. Simpler: at frame 6 entry
# offsets, tensor is at the stack spill. Try reading $rdi at frame 6.
gdb.execute("frame 6")
try:
    rdi = int(gdb.parse_and_eval("$rdi")) & (2**64-1)
    print("F6 rdi = 0x%x" % rdi)
    # try reading as ggml_tensor
    t = gdb.parse_and_eval("(struct ggml_tensor *) %d" % rdi).dereference()
    print("name=%s buffer=%s data=%s view_src=%s" % (t["name"], t["buffer"], t["data"], t["view_src"]))
except Exception as e:
    print("err", str(e)[:150])
