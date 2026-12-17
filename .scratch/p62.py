import gdb, re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
print("line1110 at 0x%x" % addr)
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
pc = int(gdb.selected_frame().pc()) & (2**64-1)
print("hit at 0x%x" % pc)
inf = gdb.selected_inferior()
for rn in ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10",
           "r11", "r12", "r13", "r14", "r15"]:
    try:
        v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
    except Exception:
        continue
    if 0x7f0000000000 < v < 0x800000000000:
        try:
            bs = bytes(inf.read_memory(v + 272, 12))
            if bs.startswith(b"kvq_tk16"):
                print("TK16 tensor at reg %s = 0x%x" % (rn, v))
                open("/tmp/tk16addr.txt", "w").write("0x%x\n" % v)
                break
        except Exception:
            pass
