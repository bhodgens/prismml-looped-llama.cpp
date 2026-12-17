import gdb

# tk16 tensor at 0x7fff913c07e0 has buffer==0. The ONLY place ->buffer is set
# is enable(). Catch enable() return and inspect tk16_all->buffer right there.
# Use a breakpoint on the log line after (no line info) - instead watchpoint
# writes to tk16+0xf8 (buffer field) after the tensors exist. Simplest: break
# on ggml_backend_buft_alloc_buffer, 2nd hit (tiles), then check the tensor.
gdb.execute("break llama_kvq_store::enable")
gdb.execute("continue")
# now step until we're past the tile block: finish enable
gdb.execute("finish")
# tk16_all address: search the libllama .data? The store instance is on heap;
# get it from the caller chain: enable is called from reserve/init via this.
# Instead read the tensor address we know: it will differ per run. Get it from
# the store: find 'this' at enable entry before finishing:
