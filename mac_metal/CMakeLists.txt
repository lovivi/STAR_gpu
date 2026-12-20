cmake_minimum_required(VERSION 3.20)
project(gpubio_mac_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(ZLIB_LIB z REQUIRED)

set(OMP_PREFIX "/opt/homebrew/opt/libomp" CACHE PATH "Homebrew libomp prefix")
set(STAR_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/STAR/source")
set(STAR_CORE_LIB "${CMAKE_CURRENT_BINARY_DIR}/libstar_core.a")

add_library(gpubio_metal_backend STATIC src/metal_align_backend.mm)
target_include_directories(gpubio_metal_backend PUBLIC include "${OMP_PREFIX}/include")
target_compile_definitions(gpubio_metal_backend PRIVATE
    GPUBIO_STAR_MMP_OPS_HEADER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/star_mmp_ops.hpp"
)
target_compile_options(gpubio_metal_backend PRIVATE -O3 -mcpu=apple-m1 -fobjc-arc -Xpreprocessor -fopenmp)
target_link_libraries(gpubio_metal_backend PUBLIC
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    "${OMP_PREFIX}/lib/libomp.dylib"
)

add_executable(probe_metal_device tools/probe_metal_device.mm)
target_include_directories(probe_metal_device PRIVATE include)
target_compile_options(probe_metal_device PRIVATE -O3 -fobjc-arc)
target_link_libraries(probe_metal_device PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})

if(EXISTS "${STAR_CORE_LIB}")
    foreach(tgt verify_operators bench_dram_scale)
        add_executable(${tgt} tests/${tgt}.cpp)
        target_include_directories(${tgt} PRIVATE
            include
            "${STAR_SRC_DIR}"
            "${OMP_PREFIX}/include"
        )
        target_compile_definitions(${tgt} PRIVATE COMPILE_FOR_MAC)
        target_compile_options(${tgt} PRIVATE
            -O3
            -Xpreprocessor -fopenmp
            -Wno-deprecated-register
            -Wno-vla-cxx-extension
            -Wno-unused-parameter
        )
        target_link_libraries(${tgt} PRIVATE
            gpubio_metal_backend
            "${STAR_CORE_LIB}"
            "${STAR_SRC_DIR}/htslib/libhts.a"
            "${OMP_PREFIX}/lib/libomp.dylib"
            ${ZLIB_LIB}
            compression
            pthread
        )
    endforeach()
endif()
