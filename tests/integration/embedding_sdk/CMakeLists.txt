cmake_minimum_required(VERSION 3.16)
project(eshkol_embedding_sdk_cold_consumer LANGUAGES C CXX)

find_package(Eshkol REQUIRED)
if(NOT TARGET Eshkol::ffi)
    message(FATAL_ERROR "Eshkol::ffi target not exported by installed prefix (missing eshkol_ffi.h or archives)")
endif()

add_executable(embedding_sdk_smoke main.c)
target_link_libraries(embedding_sdk_smoke PRIVATE Eshkol::ffi)
set_target_properties(embedding_sdk_smoke PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)
