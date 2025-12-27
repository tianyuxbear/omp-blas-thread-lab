/**
 * @file test_blas_init_timing.cpp
 * @brief Investigate WHEN OpenBLAS creates its thread pool
 *
 * Finding: OpenBLAS initialization is triggered by symbol resolution,
 * not necessarily by calling functions. If your code references any
 * OpenBLAS symbol, the library initializes at load time.
 */

#include <cblas.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

extern "C" {
int openblas_get_num_threads(void);
char *openblas_get_config(void);
}

// Count threads via /proc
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

// This runs BEFORE main() but AFTER library constructors
struct EarlyChecker {
    EarlyChecker() {
        std::cout << "[BEFORE main()] Static initializer running\n";
        std::cout << "  Process threads: " << count_process_threads() << "\n\n";
    }
} early_checker;

int main(int argc, char **argv) {
    std::cout << "============================================================\n";
    std::cout << "         OpenBLAS Initialization Timing Test\n";
    std::cout << "============================================================\n\n";

    std::cout << "[main() started]\n";
    std::cout << "  Process threads: " << count_process_threads() << "\n\n";

    // Use a function pointer to prevent compiler from optimizing away
    // This reference alone should trigger library initialization
    auto fn_ptr = &openblas_get_num_threads;

    std::cout << "[After taking function pointer address]\n";
    std::cout << "  Process threads: " << count_process_threads() << "\n\n";

    // Actually call it
    std::cout << "[After calling openblas_get_num_threads()]\n";
    int threads = fn_ptr();
    std::cout << "  openblas_get_num_threads(): " << threads << "\n";
    std::cout << "  Process threads: " << count_process_threads() << "\n\n";

    std::cout << "============================================================\n";
    std::cout << "Conclusion:\n";
    std::cout << "  Run this test in 3 ways to see the difference:\n";
    std::cout << "\n";
    std::cout << "  1. Default:\n";
    std::cout << "     xmake run test_blas_init_timing\n";
    std::cout << "\n";
    std::cout << "  2. With OPENBLAS_NUM_THREADS=24:\n";
    std::cout << "     OPENBLAS_NUM_THREADS=24 xmake run test_blas_init_timing\n";
    std::cout << "\n";
    std::cout << "  3. With OPENBLAS_NUM_THREADS=1:\n";
    std::cout << "     OPENBLAS_NUM_THREADS=1 xmake run test_blas_init_timing\n";
    std::cout << "============================================================\n";

    return 0;
}
