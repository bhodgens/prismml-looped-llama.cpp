import gdb
import re

# The stepping escapes enable (the je at 0x3a42f6 jumps to 0x3a4629 for the
# fail path; and 'finish' semantics got confused). Give up on stepping.
# DEFINITIVE TEST instead: instrument the SOURCE - add a log line right after
# the four assignments printing buffer pointers + get_base return, then run
# the repro and grep the log. 5-minute fix, no gdb gymnastics.
gdb.execute("kill")
gdb.execute("quit")
