# CTest treats PASS_REGULAR_EXPRESSION as a substitute for a successful exit.
# Mark ordinary tests that require both. Keep WILL_FAIL, exception and skip
# handling in CTest itself. Called after the directory has registered its tests.
function(eshkol_check_test_exits)
    get_property(names DIRECTORY PROPERTY TESTS)
    set(registrations "")
    foreach(name IN LISTS names)
        get_property(has_pass TEST "${name}" PROPERTY PASS_REGULAR_EXPRESSION SET)
        get_property(inverted TEST "${name}" PROPERTY WILL_FAIL)
        if(has_pass AND NOT inverted)
            string(SHA256 key "${name}")
            string(APPEND registrations "set(eshkol_check_${key} 1)\n")
            set_property(TEST "${name}" APPEND PROPERTY FAIL_REGULAR_EXPRESSION
                "ESHKOL_TEST_COMMAND_FAILED=")
        endif()
    endforeach()
    if(registrations)
        set(driver "${CMAKE_CURRENT_BINARY_DIR}/EshkolTestExit.cmake")
        configure_file("${PROJECT_SOURCE_DIR}/cmake/CheckTestExit.cmake.in" "${driver}" @ONLY)
        set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${driver}")
    endif()
endfunction()
