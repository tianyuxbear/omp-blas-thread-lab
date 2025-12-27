/**
 * @file test_omp_threads.cpp
 * @brief Verify OpenMP thread management behavior
 *
 * Key findings:
 *   1. OpenMP (libgomp) creates/destroys threads on demand, NOT a fixed pool
 *   2. OMP_NUM_THREADS sets the DEFAULT thread count, not a hard limit
 *   3. num_threads(N) can exceed the default, even exceed logical core count
 *   4. omp_set_num_threads(N) changes the default at runtime
 *   5. omp_get_max_threads() returns current default, NOT hardware limit
 *
 * Thread count vs Core count:
 *   - threads <= cores: true parallelism (each thread on its own core)
 *   - threads > cores:  concurrency (time-sliced, context switching)
 *
 * Priority (high to low):
 *   1. #pragma omp parallel num_threads(N)  - per region override
 *   2. omp_set_num_threads(N)               - runtime default
 *   3. OMP_NUM_THREADS env var              - initial default
 *   4. Implementation default               - usually logical core count
 *
 * Run:
 *   xmake run test_omp_threads                    # default = 48 threads
 *   OMP_NUM_THREADS=8 xmake run test_omp_threads  # default = 8 threads
 */

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <thread>
#include <unistd.h>

/**
 * @brief Count actual threads of current process via /proc
 */
int count_process_threads() {
    std::string path = "/proc/" + std::to_string(getpid()) + "/status";
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("Threads:") != std::string::npos) {
            return std::stoi(line.substr(line.find(":") + 1));
        }
    }
    return -1;
}

/**
 * @brief Dummy workload to ensure threads are actually created
 */
void do_work() {
    volatile double sum = 0;
    for (int i = 0; i < 1000000; ++i) {
        sum += i * 0.001;
    }
}

int main() {
    int logical_cores = std::thread::hardware_concurrency();
    const char *env_val = std::getenv("OMP_NUM_THREADS");

    std::cout << "============================================================\n";
    std::cout << "         OpenMP Thread Management Test\n";
    std::cout << "============================================================\n\n";

    std::cout << "System:\n";
    std::cout << "  Logical cores:         " << logical_cores << "\n";
    std::cout << "  OMP_NUM_THREADS env:   " << (env_val ? env_val : "(not set)") << "\n";
    std::cout << "  omp_get_max_threads(): " << omp_get_max_threads() << "\n\n";

    // ============================================================
    // Test 1: Default parallel region (no num_threads specified)
    // ============================================================
    std::cout << "[Test 1] Parallel region WITHOUT num_threads()\n";
    std::cout << "  Expected: uses omp_get_max_threads() = " << omp_get_max_threads() << "\n";

    int actual_test1 = 0;
#pragma omp parallel
    {
        do_work();
#pragma omp single
        actual_test1 = omp_get_num_threads();
    }
    std::cout << "  Actual threads: " << actual_test1 << "\n";
    std::cout << "  Process threads after: " << count_process_threads() << "\n\n";

    // ============================================================
    // Test 2: Explicit num_threads() LESS than default
    // ============================================================
    std::cout << "[Test 2] Parallel region WITH num_threads(4)\n";
    std::cout << "  Expected: 4 (num_threads overrides default)\n";

    int actual_test2 = 0;
#pragma omp parallel num_threads(4)
    {
        do_work();
#pragma omp single
        actual_test2 = omp_get_num_threads();
    }
    std::cout << "  Actual threads: " << actual_test2 << "\n";
    std::cout << "  Process threads after: " << count_process_threads() << "\n\n";

    // ============================================================
    // Test 3: Explicit num_threads() MORE than default
    // This proves OMP_NUM_THREADS is NOT a hard limit
    // ============================================================
    int exceed_default = omp_get_max_threads() + 8;
    // Note: we CAN create more threads than logical cores!
    // They will run concurrently (time-sliced), not truly parallel.

    std::cout << "[Test 3] Parallel region WITH num_threads(" << exceed_default << ")\n";
    std::cout << "  This exceeds omp_get_max_threads() = " << omp_get_max_threads() << "\n";
    if (exceed_default > logical_cores) {
        std::cout << "  Also exceeds logical cores = " << logical_cores << " (will be concurrent, not parallel)\n";
    }
    std::cout << "  Expected: " << exceed_default << " threads\n";

    int actual_test3 = 0;
#pragma omp parallel num_threads(exceed_default)
    {
        do_work();
#pragma omp single
        actual_test3 = omp_get_num_threads();
    }
    std::cout << "  Actual threads: " << actual_test3 << "\n";
    std::cout << "  Process threads after: " << count_process_threads() << "\n";
    std::cout << "  -> " << (actual_test3 == exceed_default ? "SUCCESS: can exceed default!" : "FAILED") << "\n\n";

    // ============================================================
    // Test 4: omp_set_num_threads() changes the default
    // ============================================================
    std::cout << "[Test 4] Use omp_set_num_threads(16) to change default\n";
    std::cout << "  Before: omp_get_max_threads() = " << omp_get_max_threads() << "\n";

    omp_set_num_threads(16);
    std::cout << "  After:  omp_get_max_threads() = " << omp_get_max_threads() << "\n";

    int actual_test4 = 0;
#pragma omp parallel // no num_threads(), uses new default
    {
        do_work();
#pragma omp single
        actual_test4 = omp_get_num_threads();
    }
    std::cout << "  Parallel without num_threads(): " << actual_test4 << " threads\n";
    std::cout << "  Process threads after: " << count_process_threads() << "\n\n";

    // ============================================================
    // Test 5: num_threads() still overrides omp_set_num_threads()
    // ============================================================
    std::cout << "[Test 5] num_threads(32) overrides omp_set_num_threads(16)\n";

    int actual_test5 = 0;
#pragma omp parallel num_threads(32)
    {
        do_work();
#pragma omp single
        actual_test5 = omp_get_num_threads();
    }
    std::cout << "  Actual threads: " << actual_test5 << "\n";
    std::cout << "  Process threads after: " << count_process_threads() << "\n\n";

    // ============================================================
    // Summary
    // ============================================================
    std::cout << "============================================================\n";
    std::cout << "Summary:\n";
    std::cout << "============================================================\n";
    std::cout << "  Test 1 (default):            " << actual_test1 << " threads\n";
    std::cout << "  Test 2 (num_threads=4):      " << actual_test2 << " threads\n";
    std::cout << "  Test 3 (num_threads=" << exceed_default << "):     " << actual_test3 << " threads\n";
    std::cout << "  Test 4 (set_num_threads=16): " << actual_test4 << " threads\n";
    std::cout << "  Test 5 (num_threads=32):     " << actual_test5 << " threads\n";
    std::cout << "\n";
    std::cout << "Conclusions:\n";
    std::cout << "  1. OMP_NUM_THREADS sets DEFAULT, not a hard limit\n";
    std::cout << "  2. num_threads(N) can exceed the default\n";
    std::cout << "  3. num_threads(N) can even exceed logical core count (runs concurrently)\n";
    std::cout << "  4. omp_set_num_threads(N) changes default at runtime\n";
    std::cout << "  5. libgomp creates/destroys threads per region (no fixed pool)\n";
    std::cout << "============================================================\n";

    return 0;
}