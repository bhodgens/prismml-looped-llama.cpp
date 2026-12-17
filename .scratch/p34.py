import gdb

d = gdb.execute("disassemble ggml_backend_tensor_set", to_string=True)
print(d[:700])
