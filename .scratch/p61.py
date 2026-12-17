import gdb

# Two-phase within one session: (1) start, resolve the line-1110 address,
# (2) restart cleanly with the address breakpoint + the watchpoint set from
# the assignment itself. We derive the tensor address at the bp from the
# instruction stream: at line 1110 the code is about to call get_base then
# store into tk16_all->data. The tk16_all pointer register is visible right
# before. Easiest robust route: single-step until the store to ->data
# completes, then read the stored value from memory? Instead:
# watch the LOG address: the log line prints (void*)tk16_all - parse it from
# the inferior? No.
# Cleanest: tk16_all->data write makes ->data non-zero; watch THAT via: after
# bp, do 'finish' style stepping with 'until' to line 1112, then read tk16
# address by scanning registers for a heap pointer near the ggml ctx.
# Actually simplest: set the watchpoint on the ADDRESS THE CODE WRITES:
# disasm shows the store; get its target register value by stepping one
# instruction at a time for a few steps, checking the mem write.
pc = int(gdb.selected_frame().pc()) & (2**64-1)
for i in range(24):
    ins = gdb.execute("x/i 0x%x" % pc, to_string=True)
    print("step %d pc=0x%x %s" % (i, pc, ins.strip()))
    gdb.execute("si", to_string=True)
    pc = int(gdb.selected_frame().pc()) & (2**64-1)
