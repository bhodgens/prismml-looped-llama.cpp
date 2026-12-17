import gdb

fa = int(gdb.parse_and_eval("$_siginfo._sifields._sigfault.si_addr")) & (2**64 - 1)
print("FAULT = 0x%x" % fa)
r12 = int(gdb.parse_and_eval("$r12")) & (2**64 - 1)
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
print("r12=0x%x rbx=%d" % (r12, rbx))
# mapping check
pid = gdb.selected_inferior().pid
with open("/proc/%d/maps" % pid) as fh:
    for line in fh:
        rng = line.split()[0]
        perms = line.split()[1]
        a, b = rng.split("-")
        a, b = int(a, 16), int(b, 16)
        if a <= fa < b:
            print("MAP: %s %s %s start=0x%x end=0x%x" % (rng, perms, " ".join(line.split()[5:]) if len(line.split()) > 5 else "", a, b))
            break
