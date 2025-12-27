/**
 * @file detect_threads.cpp
 * @brief Detect default thread settings for OpenMP and OpenBLAS
 *
 * Compile: g++ -fopenmp detect_threads.cpp -lopenblas -o detect_threads
 * Run:     ./detect_threads
 */

#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

// OpenBLAS header (may vary by installation)
#ifdef USE_OPENBLAS
extern "C" {
int openblas_get_num_threads(void);
int openblas_get_num_procs(void);
char *openblas_get_config(void);
char *openblas_get_corename(void);
}
#endif

// Read from /proc/cpuinfo or sysfs
int get_physical_cores() {
    // Method 1: Count unique core ids
    std::ifstream cpuinfo("/sys/devices/system/cpu/cpu0/topology/core_cpus_list");
    if (!cpuinfo.is_open()) {
        // Fallback: assume half of logical cores (if HT enabled)
        return std::thread::hardware_concurrency() / 2;
    }
    cpuinfo.close();

    // Simple heuristic: read from lscpu equivalent
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    int physical_id_max = -1;
    int cores_per_socket = 0;

    while (std::getline(file, line)) {
        if (line.find("physical id") != std::string::npos) {
            int id = std::stoi(line.substr(line.find(":") + 1));
            physical_id_max = std::max(physical_id_max, id);
        }
        if (line.find("cpu cores") != std::string::npos && cores_per_socket == 0) {
            cores_per_socket = std::stoi(line.substr(line.find(":") + 1));
        }
    }

    if (physical_id_max >= 0 && cores_per_socket > 0) {
        return (physical_id_max + 1) * cores_per_socket;
    }

    return std::thread::hardware_concurrency() / 2;
}

int main() {
    std::cout << "============================================================\n";
    std::cout << "         Thread Configuration Detection\n";
    std::cout << "============================================================\n\n";

    // ---- System Info ----
    std::cout << "【System Hardware】\n";
    std::cout << "  Logical cores (std::thread):  "
              << std::thread::hardware_concurrency() << "\n";
    std::cout << "  Physical cores (estimated):   "
              << get_physical_cores() << "\n";
    std::cout << "\n";

    // ---- Environment Variables ----
    std::cout << "【Environment Variables】\n";

    const char *omp_num = std::getenv("OMP_NUM_THREADS");
    const char *openblas_num = std::getenv("OPENBLAS_NUM_THREADS");
    const char *goto_num = std::getenv("GOTO_NUM_THREADS");
    const char *mkl_num = std::getenv("MKL_NUM_THREADS");

    std::cout << "  OMP_NUM_THREADS:       "
              << (omp_num ? omp_num : "(not set)") << "\n";
    std::cout << "  OPENBLAS_NUM_THREADS:  "
              << (openblas_num ? openblas_num : "(not set)") << "\n";
    std::cout << "  GOTO_NUM_THREADS:      "
              << (goto_num ? goto_num : "(not set)") << "\n";
    std::cout << "  MKL_NUM_THREADS:       "
              << (mkl_num ? mkl_num : "(not set)") << "\n";
    std::cout << "\n";

    // ---- OpenMP ----
    std::cout << "【OpenMP Defaults】\n";
#ifdef _OPENMP
    std::cout << "  omp_get_max_threads():     " << omp_get_max_threads() << "\n";
    std::cout << "  omp_get_num_procs():       " << omp_get_num_procs() << "\n";
    std::cout << "  omp_get_thread_limit():    " << omp_get_thread_limit() << "\n";

    // Actual threads in parallel region
    int actual_threads = 0;
#pragma omp parallel
    {
#pragma omp single
        actual_threads = omp_get_num_threads();
    }
    std::cout << "  Actual threads in region:  " << actual_threads << "\n";
#else
    std::cout << "  (OpenMP not enabled at compile time)\n";
#endif
    std::cout << "\n";

    // ---- OpenBLAS ----
    std::cout << "【OpenBLAS Defaults】\n";
#ifdef USE_OPENBLAS
    std::cout << "  openblas_get_num_threads(): " << openblas_get_num_threads() << "\n";
    std::cout << "  openblas_get_num_procs():   " << openblas_get_num_procs() << "\n";
    std::cout << "  openblas_get_corename():    " << openblas_get_corename() << "\n";
    std::cout << "  openblas_get_config():      " << openblas_get_config() << "\n";
#else
    std::cout << "  (Compile with -DUSE_OPENBLAS -lopenblas to detect)\n";
#endif
    std::cout << "\n";

    // ---- Summary ----
    std::cout << "============================================================\n";
    std::cout << "【Summary & Recommendations】\n";
    std::cout << "------------------------------------------------------------\n";

    int logical = std::thread::hardware_concurrency();
    int physical = get_physical_cores();

    std::cout << "  Your machine: " << physical << " physical / "
              << logical << " logical cores\n\n";

    std::cout << "  For CPU-bound GEMM, using physical cores is usually better\n";
    std::cout << "  because hyperthreading adds overhead without benefit.\n\n";

    std::cout << "  Recommended settings:\n";
    std::cout << "    export OMP_NUM_THREADS=" << physical << "\n";
    std::cout << "    export OPENBLAS_NUM_THREADS=" << physical << "\n";
    std::cout << "============================================================\n";

    return 0;
}