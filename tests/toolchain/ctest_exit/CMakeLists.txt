cmake_minimum_required(VERSION 3.14)
project(CheckExit NONE)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(PROJECT_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${PROJECT_SOURCE_DIR}/cmake/CheckTestExit.cmake")
set(probe [=[
import sys
case, status, *args = sys.argv[1:]
if args != ['a;b', '', r'C:\Program Files\Eshkol\bin', '']:
    sys.exit(f"unexpected arguments {args!r}")
if case != "no_marker":
    stream = sys.stderr if case == "false_positive_stderr" else sys.stdout
    print(f"PASS {case}!", file=stream)
sys.exit(int(status))
]=])
foreach(case IN ITEMS ok false_positive false_positive_stderr no_marker skipped
                      inverted plain refusal unexpected_success wrong_status)
    set(status 0)
    if(case MATCHES "^(false_positive|inverted|refusal)$")
        set(status 1)
    elseif(case STREQUAL false_positive_stderr)
        set(status 17)
    elseif(case STREQUAL wrong_status)
        set(status 2)
    elseif(case STREQUAL skipped)
        set(status 77)
    endif()
    add_test(NAME "${case}" COMMAND "${Python3_EXECUTABLE}" -c "${probe}"
        "${case}" "${status}" "a;b" "" [=[C:\Program Files\Eshkol\bin]=] "")
    if(NOT case STREQUAL plain)
        set_tests_properties("${case}" PROPERTIES PASS_REGULAR_EXPRESSION "PASS ${case}!")
    endif()
endforeach()
set_tests_properties(skipped PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(inverted PROPERTIES WILL_FAIL TRUE PASS_REGULAR_EXPRESSION "never")
set_tests_properties(refusal unexpected_success wrong_status PROPERTIES ESHKOL_EXPECTED_EXIT 1)
eshkol_check_test_exits()
