/*
 * interop_emit.h — ADR-0066 Phase 6: C11 header (--emit-c-header) and
 * Fortran 2008 ISO_C_BINDING module (--emit-fortran-mod) emitter from `.eski`.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_FRONTEND_INTEROP_EMIT_H
#define ESHKOL_FRONTEND_INTEROP_EMIT_H

#include <eshkol/frontend/module_interface.h>

#include <string>

namespace eshkol::frontend {

/** Generate a self-contained C11 header declaring all exported symbols from `iface`. */
std::string emitCHeaderFromInterface(const ModuleInterface& iface);

/** Generate a Fortran 2008 `ISO_C_BINDING` module binding all exported symbols from `iface`. */
std::string emitFortranModuleFromInterface(const ModuleInterface& iface);

}  // namespace eshkol::frontend

#endif  // ESHKOL_FRONTEND_INTEROP_EMIT_H
