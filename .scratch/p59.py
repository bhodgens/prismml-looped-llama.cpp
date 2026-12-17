import gdb

# bp on source line resolves pending BEFORE libllama loads, and 'pending'
# breakpoints with a relative filename apparently match libc first (the pthread_kill
# frame's compilation unit references llama-kvq-store.cpp? no...). Use the
# object-file-relative form after 'start':
gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
print(out.splitlines()[0])
import re
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
print("HIT the assignment line")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
gdb.execute("continue")
print("WATCH HIT:")
gdb.execute("bt 8")
