import gdb, re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
# sanity: confirm this run's tensor is at the same addr
bs = bytes(inf.read_memory(tk + 272, 12))
print("tensor check:", bs[:8])
if not bs.startswith(b"kvq_tk16"):
    # find via registers as before
    for rn in ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9",
               "r10", "r11", "r12", "r13", "r14", "r15"]:
        try:
            v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
        except Exception:
            continue
        if 0x7f0000000000 < v < 0x800000000000:
            try:
                b2 = bytes(inf.read_memory(v + 272, 12))
                if b2.startswith(b"kvq_tk16"):
                    tk = v
                    break
            except Exception:
                pass
print("watching tk16 = 0x%x" % tk)
gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
gdb.execute("continue")
print("WATCH HIT:")
gdb.execute("bt 6")
print("buffer now = 0x%x" % (int.from_bytes(bytes(inf.read_memory(tk + 0xf8, 8)), "little")))
