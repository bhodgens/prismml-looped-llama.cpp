import gdb, re

# Find thefaulting WRITE address and the base of the tile staging region from
# the process maps + registers, then compute which stage region it belongs to.
r12 = int(gdb.parse_and_eval("$r12"))
rbx = int(gdb.parse_and_eval("$rbx"))
fault = r12 + rbx*2
print("FAULT_ADDR = 0x%x (r12=0x%x rbx=%d)" % (fault, r12, rbx))

# read the map lines for the containing mapping
try:
    pid = gdb.selected_inferior().pid
    with open("/proc/%d/maps" % pid) as fh:
        for line in fh:
            parts = line.split()
            rng = parts[0]
            a, b = rng.split("-")
            a, b = int(a, 16), int(b, 16)
            if a <= fault < b:
                print("MAP: %s %s %s (start 0x%x size 0x%x)" % (rng, parts[1], " ".join(parts[5:]) if len(parts) > 5 else "", a, b - a))
except Exception as e:
    print("map err", str(e)[:100])
