import gdb

# The faulting write is r12 = staging tv16 base + li*G*cap16*D. Try each layer's
# expected stage base: stage start = tiles_stage.get() (unique_ptr raw) - find
# it via the known gguf/mirrors? Simpler: read the ELF data segment symbol?
# The store instance: poll() call chain has it as 'this' but optimized out.
# Alternative: the store pointer is stored in llama_memory_i / context - too
# deep. Use brute force: scan /proc/pid/maps rw-p anonymous regions of the
# expected staging size (2 * 56 MiB rounded = ~112 MiB) and print candidates.
fault = int(gdb.parse_and_eval("$r12"))
pid = gdb.selected_inferior().pid
print("FAULT r12 = 0x%x" % fault)
regions = []
with open("/proc/%d/maps" % pid) as fh:
    prev = None
    for line in fh:
        parts = line.split()
        rng = parts[0]
        perms = parts[1]
        a, b = rng.split("-")
        a, b = int(a, 16), int(b, 16)
        regions.append((a, b, perms, " ".join(parts[5:])))

# anon rw regions >= 100 MiB
for a, b, p, name in regions:
    if p.startswith("rw") and b - a >= 100*1024*1024 and not name:
        print("BIG rw anon: 0x%x - 0x%x (%.1f MiB) contains_fault=%s" % (
            a, b, (b-a)/1048576.0, a <= fault < b))
