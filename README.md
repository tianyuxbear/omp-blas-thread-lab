# omp-blas-thread-lab

Diagnostic tools for understanding OpenMP (libgomp) and OpenBLAS thread management: pool behavior, environment variables, and their interactions.

## Quick Start

```bash
xmake build -a
xmake run test_omp_threads          # OpenMP thread behavior
xmake run test_blas_threads         # OpenBLAS thread pool
xmake run test_blas_init_timing     # OpenBLAS initialization timing
xmake run detect_threads            # System thread configuration
```

## Key Findings

| Aspect | OpenMP (libgomp) | OpenBLAS |
|--------|------------------|----------|
| **Thread Model** | On-demand create/destroy | Expandable pool (grow only) |
| **Initialization** | First `parallel` region | Library load (before `main()`) |
| **Pool Shrinks?** | N/A (no persistent pool) | ❌ Never shrinks |
| **Default Threads** | Logical core count | Logical core count |
| **Env Variable** | `OMP_NUM_THREADS` | `OPENBLAS_NUM_THREADS` |
| **Can Exceed Cores?** | ✅ Yes (concurrent) | ✅ Yes (concurrent) |

## Test Environment

```
CPU:             Intel Xeon Silver 4310 @ 2.10GHz
Sockets:         2
Cores/Socket:    12
Threads/Core:    2
Physical Cores:  24
Logical Cores:   48
```

---

## 1. OpenMP Thread Management

### Without `OMP_NUM_THREADS`

```bash
$ xmake run test_omp_threads
```

```
System:
  Logical cores:         48
  OMP_NUM_THREADS env:   (not set)
  omp_get_max_threads(): 48

[Test 1] Parallel region WITHOUT num_threads()
  Actual threads: 48              ← uses default (logical cores)

[Test 2] Parallel region WITH num_threads(4)
  Actual threads: 4               ← clause overrides default

[Test 3] Parallel region WITH num_threads(56)
  Actual threads: 56              ← can exceed logical cores!
  -> SUCCESS: can exceed default!

[Test 4] omp_set_num_threads(16)
  omp_get_max_threads(): 16       ← changes default at runtime

[Test 5] num_threads(32) after omp_set_num_threads(16)
  Actual threads: 32              ← clause wins
```

### With `OMP_NUM_THREADS=8`

```bash
$ OMP_NUM_THREADS=8 xmake run test_omp_threads
```

```
System:
  omp_get_max_threads(): 8        ← env var sets initial default

[Test 3] num_threads(16)
  Actual threads: 16              ← can exceed OMP_NUM_THREADS!
```

### Conclusions

- **Default threads** = logical core count (if `OMP_NUM_THREADS` not set)
- **Priority**: `num_threads()` > `omp_set_num_threads()` > `OMP_NUM_THREADS`
- **No hard limit**: `num_threads(N)` can exceed logical cores (runs concurrently)
- **No persistent pool**: threads created/destroyed per region

---

## 2. OpenBLAS Thread Management

### Initialization Timing

```bash
$ xmake run test_blas_init_timing
```

```
[BEFORE main()] Static initializer running
  Process threads: 48             ← pool created before main()!

[main() started]
  Process threads: 48
```

```bash
$ OPENBLAS_NUM_THREADS=8 xmake run test_blas_init_timing
```

```
[BEFORE main()] Static initializer running
  Process threads: 8              ← env var controls initial size
```

**Key insight**: OpenBLAS creates thread pool at library load time, before `main()`.

### Pool Behavior

```bash
$ OPENBLAS_NUM_THREADS=8 xmake run test_blas_threads
```

```
[Stage 1] Initial state
  Process threads: 8              ← initial pool size from env

[Stage 2] set_num_threads(24)
  Process threads: 24             ← pool EXPANDED

[Stage 3] set_num_threads(4)
  Process threads: 24             ← pool did NOT shrink
  openblas_get_num_threads(): 4   ← but only 4 threads active

[Stage 4] set_num_threads(64)
  Process threads: 64             ← pool expanded again

[Stage 5] set_num_threads(4)
  Process threads: 64             ← still 64 (never shrinks)
  openblas_get_num_threads(): 4
```

### Conclusions

- **Initial pool size**: controlled by `OPENBLAS_NUM_THREADS` (default = logical cores)
- **Pool only grows**: `set_num_threads(N)` expands pool if N > current size
- **Pool never shrinks**: excess threads sleep (like `std::vector` capacity)
- **`get_num_threads()`**: returns *active* thread count, not pool size

---

## 3. Environment Variable Fallback

OpenBLAS checks multiple environment variables:

```
OPENBLAS_NUM_THREADS    ← highest priority
        ↓
GOTO_NUM_THREADS        ← GotoBLAS compatibility
        ↓
OMP_NUM_THREADS         ← fallback (some builds)
        ↓
logical core count      ← default
```

### Verification

```bash
$ OMP_NUM_THREADS=8 xmake run detect_threads
```

```
【Environment Variables】
  OMP_NUM_THREADS:       8
  OPENBLAS_NUM_THREADS:  (not set)

【OpenMP Defaults】
  omp_get_max_threads():     8

【OpenBLAS Defaults】
  openblas_get_num_threads(): 8   ← picks up OMP_NUM_THREADS!
```

---

## 4. API Reference

| Function | Returns |
|----------|---------|
| `omp_get_num_procs()` | Logical core count (hardware) |
| `omp_get_max_threads()` | Current default thread count |
| `openblas_get_num_procs()` | Logical core count (hardware) |
| `openblas_get_num_threads()` | Current active thread count |

---

## Tools

| Tool | Purpose |
|------|---------|
| `test_omp_threads` | OpenMP thread creation behavior |
| `test_blas_threads` | OpenBLAS pool expand/shrink behavior |
| `test_blas_init_timing` | When OpenBLAS initializes |
| `detect_threads` | System configuration overview |

## License

MIT
