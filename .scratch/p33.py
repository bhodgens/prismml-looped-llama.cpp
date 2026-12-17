import gdb

# rdi is garbage at frame 6 (assert path). The tensor pointer is the FIRST arg
# of ggml_backend_tensor_set: at frame 7's call site. Frame 7 has -g1 so the
# assembler around pc: find the 'call' and the register setup. Read the
# function args from the frame 7 stack: at the call, args are rdi/rsi/rdx/rcx.
# We can't get those at frame 7 now. Use gdb's frame 6 "info frame" to get the
# callee frame's CFA and read the spilled args? ggml_backend_tensor_set has
# prologue spill of rdi at -0x?? offset. Find via disassembly.
gdb.execute("frame 6")
pc = int(gdb.parse_and_eval("$pc")) & (2**64-1)
gdb.execute("disassemble /r 0x%x-64, 0x%x" % (pc, pc + 16), to_string=True)
d = gdb.execute("disassemble 0x%x-160, 0x%x+8" % (pc, pc), to_string=True)
print(d[-800:])
