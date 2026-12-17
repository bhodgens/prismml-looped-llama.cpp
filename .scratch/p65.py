import gdb, re, struct

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
base = addr - 0x3a429c
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
inf = gdb.selected_inferior()
# find tk16 via registers (robust)
tk = None
for rn in ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10",
           "r11", "r12", "r13", "r14", "r15"]:
    try:
        v = int(gdb.parse_and_eval("$" + rn)) & (2**64 - 1)
    except Exception:
        continue
    if 0x7f0000000000 < v < 0x800000000000:
        try:
            if bytes(inf.read_memory(v + 272, 12)).startswith(b"kvq_tk16"):
                tk = v
                break
        except Exception:
            pass
print("tk = 0x%x" % tk if tk else "tk NOT FOUND")
if tk:
    end = base + 0x3a4629  # line 1112
    for i in range(300):
        pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
        if pc >= end:
            break
        gdb.execute("si", to_string=True)
    buf = int.from_bytes(bytes(inf.read_memory(tk + 0xf8, 8)), "little")
    data = int.from_bytes(bytes(inf.read_memory(tk + 0xd8, 8)), "little")
    print("after line 1111: buffer=0x%x data=0x%x" % (buf, data))
    # keep going: watch the field to catch any later zeroing
    gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
    gdb.execute("continue")
    print("WATCH HIT:")
    gdb.execute("bt 5")
    buf = int.from_bytes(bytes(inf.read_memory(tk + 0xf8, 8)), "little")
    print("buffer now = 0x%x" % buf)
