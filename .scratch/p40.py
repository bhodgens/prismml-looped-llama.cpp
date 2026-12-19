import gdb

# At enable entry (before tiles exist). Break instead AFTER the enable log
# line: hook llama_kvq_store::enable RETURN via 'finish', then scan the heap
# around the known buffer region. We know from the crash runs the tensor was
# at 0x7fff913c07e0 (adjacent to the ctx). Get the address from the just-hit
# break of a SECOND enable? Instead: break on ggml_new_tensor_4d with F16 +
# ne[3]==n_lay? Painful.
# New plan: put a breakpoint on the enable() return via 'finish', then scan
# heap pages rw-p anon 200MB+ we saw (464.7 MiB region) for 'kvq_tk16'.
gdb.execute("break llama_kvq_store::enable")
gdb.execute("run")
gdb.execute("finish")
inf = gdb.selected_inferior()
pid = gdb.selected_inferior().pid
found = []
with open("/proc/%d/maps" % pid) as fh:
    for line in fh:
        parts = line.split()
        rng = parts[0]
        perms = parts[1]
        if not perms.startswith("rw"):
            continue
        a, b = rng.split("-")
        a, b = int(a, 16), int(b, 16)
        if b - a > 400*1024*1024 or (b - a > 64*1024*1024):
            bs = bytes(inf.read_memory(a, b - a))
            i = bs.find(b"kvq_tk16")
            if i >= 0:
                found.append(a + i - 272)
                print("kvq_tk16 tensor at 0x%x (region 0x%x size %.1f MiB)" % (a + i - 272, a, (b-a)/1048576.0))
                if len(found) >= 2:
                    break
# read buffer field of first found
if found:
    t0 = found[0]
    buf = int.from_bytes(inf.read_memory(t0 + 0xf8, 8), "little")
    data = int.from_bytes(inf.read_memory(t0 + 0xd8, 8), "little")
    print("tk16 buffer=0x%x data=0x%x" % (buf, data))
    open("/tmp/tk16addr.txt", "w").write("0x%x\n" % t0)
