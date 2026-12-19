import gdb, re

# Same as p63, but at the assignment-line stop ALSO read what buf_tiles.get()
# returns RIGHT THERE (step into line 1110 -> the get_base call is line 1110;
# we are BEFORE it). Single-step over line 1110/1111 and print the buffer
# field after each step to see whether the store ever lands.
gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
bs = bytes(inf.read_memory(tk + 272, 12))
if not bs.startswith(b"kvq_tk16"):
    print("tensor addr differs this run - aborting probe")
else:
    print("tensor ok at 0x%x" % tk)
    # disassemble the next 12 instructions to find the store to tk+0xd8/0xf8
    d = gdb.execute("disassemble 0x%x,0x%x+160" % (addr, addr), to_string=True)
    print(d[:1200])
    # step until pc passes the line-1112 address (0x...4629 - base?)
    base = addr - 0x3a429c
    end = base + 0x3a4629
    for i in range(200):
        pc = int(gdb.selected_frame().pc()) & (2**64-1)
        if pc >= end:
            break
        gdb.execute("si", to_string=True)
    buf = int.from_bytes(bytes(inf.read_memory(tk + 0xf8, 8)), "little")
    data = int.from_bytes(bytes(inf.read_memory(tk + 0xd8, 8)), "little")
    print("after stepping past line 1111: buffer=0x%x data=0x%x" % (buf, data))
