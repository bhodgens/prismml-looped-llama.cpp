import gdb

# The run died right when we set the watchpoint (the SIGABRT from the FIRST
# continue consumed the stop; then 'watch' ran against a dead process? No:
# the sequence was bp 1111 (pending, never hit because SIGABRT came first?).
# Look: SIGABRT happened BEFORE the watchpoint line. So bp 1111 never hit:
# 'break llama-kvq-store.cpp:1111' was pending and resolved WRONGLY again?
# Print bp info:
print(gdb.execute("info breakpoints", to_string=True))
