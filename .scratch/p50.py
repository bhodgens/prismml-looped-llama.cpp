import gdb

# bp '1138' became PENDING (never resolved: no 1138 in the current TU? the
# source shifted - the -g1 build has the OLD line table where the tile block
# sits elsewhere). Find the actual line of the assignment in the COMPILED
# line table: use 'info line llama-kvq-store.cpp:1111'
for ln in [1110, 1111, 1124, 1128, 1132, 1139]:
    out = gdb.execute("info line llama-kvq-store.cpp:%d" % ln, to_string=True).strip()
    print(out.splitlines()[0])
