import gdb

# Do it in two phases inside one script: (1) run to SIGABRT, note tk16 address
# (0x7fff913c07e0). (2) We cannot restart with watchpoints pre-set because the
# address is only valid later. BUT hardware watchpoints CAN be set with
# pending? No. Alternative: break at the SIGABRT, then REVERSE-debug not
# available. Instead use 'rwatch'? no.
# The key measurement: at bp 1138 (which resolves to line 1138 = the log line
# at the END of the tile block, AFTER the assignments), buffer was ALREADY 0.
# Verify what line bp '1138' actually landed on and whether the assignment
# lines 1110-1113 executed: single-step from the bp hit and watch. Get the bp
# pc and disasm backward to see if 1110/1111 assignment ran (they set
# tk16->data). data was 0 => they did NOT run => bp 1138 landed BEFORE them?
# line 1138 is '}' of the else? Actually our edit shifted lines: check what
# source line the bp address maps to.
gdb.execute("break llama-kvq-store.cpp:1138")
gdb.execute("run")
f = gdb.selected_frame()
pc = int(f.pc()) & (2**64-1)
print("bp pc = 0x%x" % pc)
print(gdb.execute("info line *0x%x" % pc, to_string=True).strip())
# disasm a bit before to identify the get_base call + the store to ->buffer
print(gdb.execute("disassemble 0x%x-96,0x%x+8" % (pc, pc), to_string=True)[-700:])
