#!/usr/bin/env bash
# Single source of truth for Eshkol release-readiness environment variables.
# Sourced by scripts/run_v1_3_readiness.sh and release gate scripts so timeout
# budgets and ICC repository bindings cannot drift between Steps 19-23.

: "${ICC_BIN:=icc}"
: "${ICC_REPO:=eshkol_lang}"
: "${ICC_REPO_NAME:=$ICC_REPO}"
: "${VM_PARITY_TIMEOUT:=240}"
: "${ENGINE_PARITY_TIMEOUT:=$VM_PARITY_TIMEOUT}"

export ICC_BIN ICC_REPO ICC_REPO_NAME VM_PARITY_TIMEOUT ENGINE_PARITY_TIMEOUT
