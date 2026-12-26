/*
 * os_k5_scene_bridge.c — Capability-confined ADR-0070 scene_v1 submission
 * bridge for the Eshkol OS K5 compositor (keeps os_k5_k6_services.c 100%
 * -ffreestanding / zero-libm).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/graphics/os_k5_scene_bridge.h>
#include <string.h>

eshkol_os_k56_status_t eshkol_os_compositor_submit_scene_v1(
    eshkol_os_compositor_t* comp,
    const eshkol_os_surface_handle_t* handle,
    const void* scene_buf,
    size_t scene_bytes,
    uint32_t clear_xrgb8888,
    EshkolSceneRasterStats* out_stats) {
    if (!comp || !comp->framebuffer || !handle || !scene_buf ||
        scene_bytes < sizeof(EshkolSceneHeader)) {
        return ESHKOL_K56_ERR_INVALID_ARG;
    }
    if (handle->surface_id >= ESHKOL_OS_COMP_MAX_SURFACES) {
        return ESHKOL_COMP_ERR_BAD_SURFACE;
    }
    const eshkol_os_surface_desc_t* s = &comp->surfaces[handle->surface_id];
    if (!s->active || s->generation != handle->generation ||
        s->owner_badge != handle->owner_badge || s->cap_id != handle->cap_id) {
        return ESHKOL_COMP_ERR_BAD_SURFACE;
    }
    if ((s->rights & ESHKOL_CAP_RIGHT_WRITE) == 0ULL) {
        comp->ro_traps++;
        return ESHKOL_COMP_ERR_RO_TRAP;
    }

    /* Fail-closed scene_v1 wire validation before touching the framebuffer. */
    if (eshkol_scene_v1_validate(scene_buf, scene_bytes, NULL) != ESHKOL_SCENE_OK) {
        return ESHKOL_K56_ERR_INVALID_ARG;
    }

    EshkolSceneHeader hdr;
    memcpy(&hdr, scene_buf, sizeof(hdr));
    if (hdr.viewport_w > s->width || hdr.viewport_h > s->height ||
        (uint64_t)s->x + (uint64_t)hdr.viewport_w > (uint64_t)comp->fb_width ||
        (uint64_t)s->y + (uint64_t)hdr.viewport_h > (uint64_t)comp->fb_height) {
        return ESHKOL_COMP_ERR_BOUNDS;
    }

    uint32_t* surface_origin =
        comp->framebuffer + (size_t)s->y * (size_t)comp->fb_width + (size_t)s->x;
    int rc = eshkol_scene_v1_rasterize_cpu(
        scene_buf,
        scene_bytes,
        surface_origin,
        comp->fb_width,
        clear_xrgb8888,
        out_stats);
    if (rc != ESHKOL_SCENE_OK) {
        return ESHKOL_K56_ERR_INVALID_ARG;
    }
    comp->writes_committed++;
    return ESHKOL_K56_OK;
}
