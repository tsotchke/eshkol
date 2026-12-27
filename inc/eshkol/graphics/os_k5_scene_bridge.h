#ifndef ESHKOL_GRAPHICS_OS_K5_SCENE_BRIDGE_H
#define ESHKOL_GRAPHICS_OS_K5_SCENE_BRIDGE_H

#include <eshkol/core/os_k5_k6_services.h>
#include <eshkol/graphics/scene_v1.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Capability-confined ADR-0070 scene_v1 submission into an OS K5 compositor
 * surface. Enforces:
 *   1. Valid surface handle with ESHKOL_CAP_RIGHT_WRITE;
 *   2. Fail-closed O(N) scene_v1 wire validation;
 *   3. Viewport confinement: hdr->viewport_w <= surface.width and
 *      hdr->viewport_h <= surface.height;
 *   4. Zero-heap-allocation Tier-3 CPU rasterization directly into the
 *      surface's sub-rectangle of comp->framebuffer.
 */
eshkol_os_k56_status_t eshkol_os_compositor_submit_scene_v1(
    eshkol_os_compositor_t* comp,
    const eshkol_os_surface_handle_t* handle,
    const void* scene_buf,
    size_t scene_bytes,
    uint32_t clear_xrgb8888,
    EshkolSceneRasterStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_GRAPHICS_OS_K5_SCENE_BRIDGE_H */
