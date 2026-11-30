cmake_minimum_required(VERSION 3.24)
project(denovi_blobby_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_executable(denovi_blobby_cuda
    cuda/main_denovi_demo.cu
)

target_include_directories(denovi_blobby_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
)

target_compile_options(denovi_blobby_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall,-Wextra,-Werror>
)

find_package(OpenGL)
find_package(GLUT)
if(OpenGL_FOUND AND GLUT_FOUND)
    add_executable(denovi_blobby_interactive
        cuda/main_denovi_interactive.cu
    )
    target_include_directories(denovi_blobby_interactive PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    )
    target_compile_options(denovi_blobby_interactive PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall,-Wextra,-Werror>
    )
    target_link_libraries(denovi_blobby_interactive PRIVATE OpenGL::GL GLUT::GLUT)
endif()
