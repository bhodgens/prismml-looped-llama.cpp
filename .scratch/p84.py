import gdb

fa = int(gdb.parse_and_eval("$_siginfo._sifields._sigfault.si_addr")) & (2**64 - 1)
print("FAULT = 0x%x" % fa)
for rn in ("r12", "r14", "rsi", "rbx", "r13"):
    v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
    print("%s = 0x%x" % (rn, v))
# frame 3 (publish_fit_range): the stage_tk/stage_tv values passed: recompute
# from this->tiles_stage via frame 4's 'this'? Not available. Use r14 (looks
# like a stage base 0x...010 aligned like the malloc) and r12 (0x...8010):
# r14 = 0x7ffadffff010, r12 = 0x7ffad17a8010. r14 - r12 = ?
r12 = int(gdb.parse_and_eval("$r12")) & (2**64 - 1)
r14 = int(gdb.parse_and_eval("$r14")) & (2**64 - 1)
print("r14-r12 = 0x%x = %d" % (r14 - r12, r14 - r12))
print("fault - r12 = 0x%x" % (fa - r12))
print("fault - r14 = 0x%x" % (fa - r14))
