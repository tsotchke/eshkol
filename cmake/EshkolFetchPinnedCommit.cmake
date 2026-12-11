# Fetches a single pinned commit at depth 1 and verifies the checkout lands
# exactly on it. Meant to be used as a FetchContent_Declare(... DOWNLOAD_COMMAND
# ...) step, replacing a full-history `git clone` + `git checkout <sha>` with
# `git fetch --depth 1 origin <sha>` + `git checkout --detach FETCH_HEAD`.
#
# The pinned commit sha IS the integrity check: there is no separate archive
# hash to verify, because `git rev-parse HEAD` either reports exactly
# REVISION after the checkout, or this script fails configure outright.
#
# Usage (run with `cmake -P`, normally only from FetchContent's generated
# download step):
#   cmake -DREPOSITORY=<git-url> -DREVISION=<40-hex-sha> -DSOURCE_DIR=<dir>
#         [-DSUBMODULES=ON] -P EshkolFetchPinnedCommit.cmake
#
# Idempotent: if SOURCE_DIR is already a clean checkout of REVISION (and, with
# SUBMODULES, its submodules are already initialized), this makes no network
# call at all.
#
# On a network failure this re-emits git's own stderr verbatim so text such as
# "RPC failed", "early EOF" and "unexpected disconnect while reading sideband
# packet" stays visible to scripts/cmake_configure_retry.py's signature match.
#
# Copyright (C) tsotchke
# SPDX-License-Identifier: MIT

if(NOT DEFINED REPOSITORY OR REPOSITORY STREQUAL "")
    message(FATAL_ERROR "EshkolFetchPinnedCommit: REPOSITORY is required")
endif()

if(NOT DEFINED REVISION)
    message(FATAL_ERROR "EshkolFetchPinnedCommit: REVISION is required")
endif()
string(LENGTH "${REVISION}" _eshkol_revision_len)
if(NOT _eshkol_revision_len EQUAL 40 OR NOT REVISION MATCHES "^[0-9a-fA-F]+$")
    message(FATAL_ERROR
        "EshkolFetchPinnedCommit: REVISION must be a full 40-hex commit sha, got '${REVISION}'")
endif()

if(NOT DEFINED SOURCE_DIR OR SOURCE_DIR STREQUAL "")
    message(FATAL_ERROR "EshkolFetchPinnedCommit: SOURCE_DIR is required")
endif()

if(NOT DEFINED SUBMODULES)
    set(SUBMODULES OFF)
endif()

find_package(Git QUIET)
if(NOT GIT_EXECUTABLE)
    find_program(GIT_EXECUTABLE git)
endif()
if(NOT GIT_EXECUTABLE)
    message(FATAL_ERROR "EshkolFetchPinnedCommit: git executable not found")
endif()

# Run `git <ARGN>` in SOURCE_DIR, capturing rc/stdout/stderr into
# _eshkol_git_rc / _eshkol_git_out / _eshkol_git_err in the caller's scope.
function(_eshkol_git)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" ${ARGN}
        WORKING_DIRECTORY "${SOURCE_DIR}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    set(_eshkol_git_rc "${_rc}" PARENT_SCOPE)
    set(_eshkol_git_out "${_out}" PARENT_SCOPE)
    set(_eshkol_git_err "${_err}" PARENT_SCOPE)
endfunction()

# --- idempotency check: already at the pinned commit, clean, no network ----
set(_eshkol_already_pinned FALSE)
if(EXISTS "${SOURCE_DIR}/.git")
    _eshkol_git(rev-parse HEAD)
    if(_eshkol_git_rc EQUAL 0 AND _eshkol_git_out STREQUAL "${REVISION}")
        _eshkol_git(status --porcelain)
        if(_eshkol_git_rc EQUAL 0 AND _eshkol_git_out STREQUAL "")
            if(SUBMODULES)
                _eshkol_git(submodule status)
                # A line beginning with '-' means a submodule is not yet
                # initialized/checked out.
                if(_eshkol_git_rc EQUAL 0 AND NOT _eshkol_git_out MATCHES "(^|\n)-")
                    set(_eshkol_already_pinned TRUE)
                endif()
            else()
                set(_eshkol_already_pinned TRUE)
            endif()
        endif()
    endif()
endif()

if(_eshkol_already_pinned)
    message(STATUS "EshkolFetchPinnedCommit: ${SOURCE_DIR} already at ${REVISION}, no fetch needed")
    return()
endif()

file(MAKE_DIRECTORY "${SOURCE_DIR}")

if(NOT EXISTS "${SOURCE_DIR}/.git")
    _eshkol_git(init --quiet "${SOURCE_DIR}")
    if(NOT _eshkol_git_rc EQUAL 0)
        message(FATAL_ERROR "EshkolFetchPinnedCommit: git init of ${SOURCE_DIR} failed:\n${_eshkol_git_err}")
    endif()
endif()

_eshkol_git(remote)
if(_eshkol_git_out MATCHES "(^|\n)origin($|\n)")
    _eshkol_git(remote set-url origin "${REPOSITORY}")
else()
    _eshkol_git(remote add origin "${REPOSITORY}")
endif()
if(NOT _eshkol_git_rc EQUAL 0)
    message(FATAL_ERROR
        "EshkolFetchPinnedCommit: failed to point the origin remote at ${REPOSITORY}:\n${_eshkol_git_err}")
endif()

_eshkol_git(-c protocol.version=2 fetch --depth 1 --no-tags origin "${REVISION}")
if(NOT _eshkol_git_rc EQUAL 0)
    message(FATAL_ERROR
        "EshkolFetchPinnedCommit: git fetch of ${REVISION} from ${REPOSITORY} failed:\n${_eshkol_git_err}")
endif()

_eshkol_git(checkout --force --detach FETCH_HEAD)
if(NOT _eshkol_git_rc EQUAL 0)
    message(FATAL_ERROR
        "EshkolFetchPinnedCommit: git checkout of FETCH_HEAD (expected ${REVISION}) failed:\n${_eshkol_git_err}")
endif()

if(SUBMODULES)
    _eshkol_git(submodule update --init --depth 1 --recursive)
    if(NOT _eshkol_git_rc EQUAL 0)
        message(FATAL_ERROR
            "EshkolFetchPinnedCommit: git submodule update for ${REPOSITORY}@${REVISION} failed:\n${_eshkol_git_err}")
    endif()
endif()

_eshkol_git(rev-parse HEAD)
if(NOT _eshkol_git_rc EQUAL 0 OR NOT _eshkol_git_out STREQUAL "${REVISION}")
    message(FATAL_ERROR
        "EshkolFetchPinnedCommit: checked-out HEAD '${_eshkol_git_out}' does not match the pinned "
        "revision '${REVISION}' for ${REPOSITORY} -- refusing to use this checkout")
endif()

message(STATUS "EshkolFetchPinnedCommit: ${REPOSITORY} pinned at ${REVISION} -> ${SOURCE_DIR}")
