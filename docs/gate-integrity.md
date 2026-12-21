# Gate integrity

This file states three rules for the test gates in this repository.
Each rule exists because a gate passed while the code was broken.
The gate script is `scripts/gate-suite.sh`.

## Rule 1: a gate must build what it runs

A gate must compile the test sources it intends to run, and must fail when the
build fails.

Failure this prevents: the tests did not compile for several weeks (issue #156).
The build of the test binaries failed, so every "run the tests" step executed
nothing. No step reported this, because no step checked the build result. Eight
defects reached the tree while the test suite was green by absence.

How the gate implements it: `scripts/gate-suite.sh` configures the build with
`-DLLAMA_BUILD_TESTS=ON`, then builds every `test-*` target. A compile error is
a hard failure. The gate prints the file and line of the first error, and the
log path.

## Rule 2: a gate must prove it completed

A gate must compare a reported completion count against an expected count that
is stored in the gate.

Failure this prevents: a flash attention sweep stopped at case 5019 of 6441
with an assert (issue #172). The run printed plausible per-case lines. A report
quoted it as a full sweep. Nobody compared the number of cases that ran against
the number of cases that should run.

How the gate implements it: `test-backend-ops` prints one completion line at the
end of a run:

```
[gate] cases_run=<n> cases_failed=<n> backends=<passed>/<total>
```

The gate parses `cases_run` and compares it with the expected count for the
filter. If the count differs, the gate fails and prints both numbers. If the
line is missing, the gate fails. A non-zero exit status or an abort also fails.

## Rule 3: a gate must prove the output was written

A gate must show that an op wrote its destination. Comparing an op against a
reference is not sufficient. Both sides can be read from memory that the kernel
never touched.

Failure this prevents: the mmvq kernel computed dot products and never stored
them (issue #169). `test-backend-ops` compared outputs against a CPU reference,
but no check proved that the destination changed.

How the gate implements it: before an op runs, `test-backend-ops` fills the
destination tensor with a NaN byte pattern. After the graph runs, it reads the
destination back. If no byte changed, the test fails and prints the op name and
the shape:

```
[MUL_MAT(type_a=Q4_K,...)] dst not written (...) FAIL
```

The probe runs on every test case. It is not active in perf, grad or support
mode. It is skipped for ops whose result aliases an input (in-place ops and
views), because the fill would corrupt the input. It is skipped for empty
tensors. An op that leaves the destination unchanged on purpose must be added
to `dst_write_allowlist` in `tests/test-backend-ops.cpp`, with a comment.

## Determinism

`test-backend-ops` seeds the input tensors from `std::random_device` by default.
A flaky case is then not reproducible. Pass `--seed <n>` to pin the inputs:

```
build/bin/test-backend-ops test -b CPU -o MUL_MAT --seed 20260101
```

The gate pins a seed for every `test-backend-ops` cell.

## How to run the gate

```
scripts/gate-suite.sh
```

The script uses `build/` by default. Environment variables:

* `GATE_BUILD` - build directory (default: `<repo>/build`)
* `GATE_JOBS` - parallel compile jobs (default: number of CPUs)
* `GATE_SEED` - seed for `test-backend-ops` cells (default: 20260101)
* `GATE_LOGDIR` - log directory (default: `<repo>/.scratch/gate-suite/<utc stamp>`)
* `GATE_CELLS` - run only these cells, comma separated names
* `GATE_SKIP` - skip these cells, comma separated names

The script prints one summary line per cell. On failure it prints the cell
name, the reason, and the log path. The exit status is non-zero when any cell
fails.

A compile error looks like this:

```
FAIL build: compile error: tests/test-backend-ops.cpp:120:10: error: ...
```

A short sweep looks like this:

```
FAIL bo-ssm-conv: reported 37 cases, expected 60
```

A kernel that does not write looks like this:

```
FAIL bo-mul-mat-small: 1 case failed: [MUL_MAT(...)] dst not written
```

## Changing a cell

The expected case count is part of the gate. When a filter selects more or fewer
cases, the gate fails on purpose. Update the count in `scripts/gate-suite.sh`
and say why in the commit message. Do not delete a cell to make the gate pass.
