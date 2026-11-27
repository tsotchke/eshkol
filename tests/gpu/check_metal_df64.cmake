execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env ESHKOL_GPU_PRECISION=high ESHKOL_VERBOSE=1 "${PROBE}"
    RESULT_VARIABLE result OUTPUT_VARIABLE measured ERROR_VARIABLE diagnostics)
message("${measured}")
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Metal precision checks failed (${result})\n${diagnostics}")
endif()
foreach(k IN ITEMS 1 256 4096)
    if(NOT diagnostics MATCHES "\\[GPU\\] df64 completed:[^\n]*\\(M=16 K=${k} N=16\\)")
        message(FATAL_ERROR "Missing Metal df64 dispatch for K=${k}\n${diagnostics}")
    endif()
endforeach()
