-- xmake.lua
set_project("matmul-cpu")
set_languages("c++17")

add_rules("plugin.compile_commands.autoupdate", {outputdir = "build"})

-- Locate or download OpenBLAS
add_requires("openblas")

target("detect_threads")
    set_kind("binary")

    -- source file
    add_files("src/detect_threads.cpp")

    -- enable OpenBLAS detection
    add_defines("USE_OPENBLAS")

    -- OpenMP support
    add_cxflags("-fopenmp", {force = true})
    add_ldflags("-fopenmp", {force = true})

    -- link against OpenBLAS
    add_packages("openblas")

target("test_omp_threads")
    set_kind("binary")
    
    -- source file
    add_files("src/test_omp_threads.cpp")

    -- OpenMP support
    add_cxflags("-fopenmp", {force = true})
    add_ldflags("-fopenmp", {force = true})

target("test_blas_threads")
    set_kind("binary")

    -- source file
    add_files("src/test_blas_threads.cpp")

    -- link against OpenBLAS
    add_packages("openblas")

target("test_blas_init_timing")
    set_kind("binary")

    -- source file
    add_files("src/test_blas_init_timing.cpp")

    -- link against OpenBLAS
    add_packages("openblas")