/**
 * @file test_blas_threads.cpp
 * @brief Verify OpenBLAS thread pool creation and scaling behavior
 *
 * This test demonstrates:
 *   1. Thread pool is created on first BLAS call (lazy init)
 *   2. Pool size is determined by openblas_set_num_threads() before first call
 *   3. Pool can expand when larger thread count is requested
 *   4. Pool never shrinks (excess threads sleep)
 *
 * Compile: g++ test_blas_threads.cpp -lopenblas -o test_blas_threads
 * Run:     ./test_blas_threads
 */

#include <cblas.h>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unistd.h>

// OpenBLAS runtime API (declared in cblas.h or openblas_config.h)
extern "C" {
int openblas_get_num_threads(void);
int openblas_get_num_procs(void);
void openblas_set_num_threads(int num);
char *openblas_get_config(void);
}

/**
 * @brief Count actual threads of current process via /proc
 * @return Number of threads (including main thread)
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
 * @brief Run a small GEMM to trigger OpenBLAS thread pool initialization
 */
void run_small_gemm() {
    const int N = 256;
    float *A = new float[N * N]();
    float *B = new float[N * N]();
    float *C = new float[N * N]();

    // Initialize with some values
    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>(i % 100) * 0.01f;
        B[i] = static_cast<float>(i % 100) * 0.01f;
    }

    // C = A * B^T (typical LLM inference pattern)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);

    delete[] A;
    delete[] B;
    delete[] C;
}

int main() {
    int logical_cores = std::thread::hardware_concurrency();
    int half_cores = logical_cores / 2;

    std::cout << "============================================================\n";
    std::cout << "         OpenBLAS Thread Pool Behavior Test\n";
    std::cout << "============================================================\n\n";

    std::cout << "System: " << logical_cores << " logical cores\n\n";

    // ------------------------------------------------------------
    // Stage 1: Before any OpenBLAS API call
    // IMPORTANT: Don't call ANY openblas_* function before this!
    // Even openblas_get_config() or openblas_get_num_threads()
    // can trigger initialization and thread pool creation.
    // ------------------------------------------------------------
    std::cout << "[Stage 1] Before ANY OpenBLAS API call\n";
    std::cout << "  Process threads: " << count_process_threads() << "\n";
    std::cout << "  -> Thread pool should NOT exist yet\n\n";

    // ------------------------------------------------------------
    // Stage 1b: Call openblas_get_num_threads() - does this trigger init?
    // ------------------------------------------------------------
    std::cout << "[Stage 1b] After calling openblas_get_num_threads()\n";
    int configured_threads = openblas_get_num_threads();
    std::cout << "  openblas_get_num_threads(): " << configured_threads << "\n";
    std::cout << "  Process threads: " << count_process_threads() << "\n";
    std::cout << "  -> Check if query functions trigger initialization\n\n";

    // Print config info now (after we've measured the effect of get_num_threads)
    std::cout << "OpenBLAS config: " << openblas_get_config() << "\n\n";

    // ------------------------------------------------------------
    // Stage 2: Set to half cores, then first BLAS computation
    // ------------------------------------------------------------
    std::cout << "[Stage 2] Set num_threads(" << half_cores << "), then first BLAS computation\n";
    openblas_set_num_threads(half_cores);
    std::cout << "  After set_num_threads(), before GEMM:\n";
    std::cout << "    Process threads: " << count_process_threads() << "\n";

    run_small_gemm();

    std::cout << "  After GEMM:\n";
    std::cout << "    Process threads: " << count_process_threads() << "\n";
    std::cout << "    openblas_get_num_threads(): " << openblas_get_num_threads() << "\n\n";

    // ------------------------------------------------------------
    // Stage 3: Reduce to 4 threads
    // ------------------------------------------------------------
    std::cout << "[Stage 3] Set num_threads(4), run BLAS\n";
    openblas_set_num_threads(4);
    run_small_gemm();
    std::cout << "  Process threads: " << count_process_threads() << "\n";
    std::cout << "  openblas_get_num_threads(): " << openblas_get_num_threads() << "\n";
    std::cout << "  -> Pool should NOT shrink\n\n";

    // ------------------------------------------------------------
    // Stage 4: Expand to full cores
    // ------------------------------------------------------------
    std::cout << "[Stage 4] Set num_threads(" << logical_cores << "), run BLAS\n";
    openblas_set_num_threads(logical_cores);
    run_small_gemm();
    std::cout << "  Process threads: " << count_process_threads() << "\n";
    std::cout << "  openblas_get_num_threads(): " << openblas_get_num_threads() << "\n";
    std::cout << "  -> Pool should expand\n\n";

    // ------------------------------------------------------------
    // Stage 5: Back to small count
    // ------------------------------------------------------------
    std::cout << "[Stage 5] Set num_threads(4), run BLAS\n";
    openblas_set_num_threads(4);
    run_small_gemm();
    std::cout << "  Process threads: " << count_process_threads() << "\n";
    std::cout << "  openblas_get_num_threads(): " << openblas_get_num_threads() << "\n";
    std::cout << "  -> Pool should still be " << logical_cores << "\n\n";

    // ------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------
    std::cout << "============================================================\n";
    std::cout << "Summary:\n";
    std::cout << "  - OPENBLAS_NUM_THREADS controls initial pool size\n";
    std::cout << "  - openblas_set_num_threads(N) can EXPAND pool if N > current size\n";
    std::cout << "  - Pool never shrinks (unused threads sleep)\n";
    std::cout << "  - Pool behaves like std::vector capacity (grows, never shrinks)\n";
    std::cout << "============================================================\n";

    return 0;
}