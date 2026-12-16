cmake_minimum_required(VERSION 3.20)

option(GPUBIO_USE_HIP "Compile with AMD ROCm HIP instead of NVIDIA CUDA" OFF)

if(GPUBIO_USE_HIP)
    project(gpubio_cuda_hip LANGUAGES CXX HIP)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
else()
    project(gpubio_cuda_hip LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    find_package(CUDAToolkit REQUIRED)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

if(GPUBIO_USE_HIP)
    set_source_files_properties(src/cuda_hip_align_backend.cu PROPERTIES LANGUAGE HIP)
endif()

add_library(gpubio_cuda_hip_backend STATIC
    src/cuda_hip_align_backend.cu
)

target_include_directories(gpubio_cuda_hip_backend PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)

if(GPUBIO_USE_HIP)
    target_compile_definitions(gpubio_cuda_hip_backend PRIVATE __HIP_PLATFORM_AMD__=1 GPUBIO_USE_HIP=1)
    target_compile_options(gpubio_cuda_hip_backend PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -fPIC>)
else()
    target_compile_definitions(gpubio_cuda_hip_backend PRIVATE GPUBIO_ENABLE_CUDA=1)
    target_compile_options(gpubio_cuda_hip_backend PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
    target_link_libraries(gpubio_cuda_hip_backend PUBLIC CUDA::cudart)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(gpubio_cuda_hip_backend PUBLIC OpenMP::OpenMP_CXX)
endif()

if(DEFINED STAR_SRC_DIR AND DEFINED STAR_CORE_LIB AND EXISTS "${STAR_CORE_LIB}")
    foreach(tgt verify_operators_cuda_hip bench_dram_scale_cuda_hip)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${tgt}.cpp")
            add_executable(${tgt} tests/${tgt}.cpp)
            target_include_directories(${tgt} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${STAR_SRC_DIR}
                ${STAR_SRC_DIR}/htslib
            )
            target_link_libraries(${tgt} PRIVATE
                gpubio_cuda_hip_backend
                "${STAR_CORE_LIB}"
                "${STAR_SRC_DIR}/htslib/libhts.a"
                z
                pthread
            )
        endif()
    endforeach()
endif()
