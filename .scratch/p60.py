import gdb

# CRITICAL FINDING in this run: tk16ptr = 0x7fff913c07a0 but our watchpoint
# watched 0x7fff913c07e0 (=07a0 + 0x40)! The tensor ADDRESS varies per run.
# The +0xf8 buffer field of tensor 0x...07a0 is 0x...0898. The SIGABRT "watch
# hit" at the end was just the assert; the watchpoint never fired because we
# watched the WRONG address (previous run's tensor + 0x40 off).
# Redo with the correct address read at runtime: after the bp at line 1110,
# tk16_all->data is set on the NEXT line. Read the tensor address from the
# instruction operands: get_base result stored to tk16_all->data. Simpler:
# read the log value at runtime is not possible - but we can compute:
# tk16ptr logged AFTER the block. At the bp (line 1110), tk16_all is a live
# variable in the frame? -g1 kept locals minimal. The bp pc is in enable; the
# assignment target ptr is in a register at that point. Disasm around:
pc = int(gdb.selected_frame().pc()) & (2**64-1)
d = gdb.execute("disassemble 0x%x-32,0x%x+64" % (pc, pc), to_string=True)
print(d)
