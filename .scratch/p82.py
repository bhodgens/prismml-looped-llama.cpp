import gdb

# At the SIGSEGV inside kvq_test_write_tile_row: registers + fault addr.
fa = int(gdb.parse_and_eval("$_siginfo._sifields._sigfault.si_addr")) & (2**64 - 1)
print("FAULT = 0x%x" % fa)
for rn in ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10",
           "r11", "r12", "r13", "r14", "r15"]:
    try:
        v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
        print("%s = 0x%x" % (rn, v))
    except Exception:
        pass
# frame 2 args via pc-block
gdb.execute("frame 2")
f = gdb.selected_frame()
blk = gdb.block_for_pc(f.pc())
vals = {}
b = blk
while b:
    try:
        for s in b:
            if s.name in ("tk16", "tv16", "tk_step", "tv_step", "slot", "cap16", "C", "G") and s.name not in vals:
                try:
                    vals[s.name] = s.value(f)
                except Exception:
                    pass
    except Exception:
        pass
    b = b.superblock
for k, v in vals.items():
    print("f2 %s = %s" % (k, v))
