import gdb
import re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:2373", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
a2373 = int(m.group(1), 16)
base = a2373 - (0x3a62d5 - 0x3a62d5)  # unknown; compute from symbol instead
# use enable symbol trick: get publish_fit_range entry offset
s = gdb.execute("info symbol 0x%x" % a2373, to_string=True).strip()
print("line2373 sym:", s)
# Now break at 2373 by address: a2373 already correct runtime addr
gdb.execute("break *0x%x" % a2373)
gdb.execute("continue")
inf = gdb.selected_inferior()
# read registers: the tk16 arg register is not directly known; instead scan
# registers for a pointer P such that P <= fault < P + 232MB (staging) or
# equals device base. Just print all regs.
for rn in ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10",
           "r11", "r12", "r13", "r14", "r15"]:
    try:
        v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
        print("%s = 0x%x" % (rn, v))
    except Exception:
        pass
print("FAULT =", hex(int(gdb.parse_and_eval("$_siginfo._sifields._sigfault.si_addr")) & (2**64 - 1)))
