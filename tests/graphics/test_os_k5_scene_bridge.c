#include <eshkol/graphics/os_k5_scene_bridge.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    static uint32_t fb[64 * 64];
    eshkol_os_compositor_t comp;
    if (eshkol_os_compositor_init(&comp, fb, 64u, 64u) != ESHKOL_K56_OK) {
        fprintf(stderr, "FAIL: compositor init\n");
        return 1;
    }

    eshkol_os_surface_handle_t rw_surf;
    if (eshkol_os_compositor_create_surface(
            &comp, 1u, 100u,
            ESHKOL_CAP_RIGHT_READ | ESHKOL_CAP_RIGHT_WRITE,
            16u, 16u, 32u, 32u, &rw_surf) != ESHKOL_K56_OK) {
        fprintf(stderr, "FAIL: create rw surface\n");
        return 1;
    }

    eshkol_os_surface_handle_t ro_surf;
    if (eshkol_os_compositor_create_surface(
            &comp, 2u, 200u,
            ESHKOL_CAP_RIGHT_READ,
            0u, 0u, 16u, 16u, &ro_surf) != ESHKOL_K56_OK) {
        fprintf(stderr, "FAIL: create ro surface\n");
        return 1;
    }

    /* Build a minimal valid 1-node ROUNDED_QUAD scene_v1 frame (32x32). */
    struct {
        EshkolSceneHeader hdr;
        EshkolSceneNode node;
    } frame;
    memset(&frame, 0, sizeof(frame));
    frame.hdr.magic[0] = 'E';
    frame.hdr.magic[1] = 'S';
    frame.hdr.magic[2] = 'C';
    frame.hdr.magic[3] = '1';
    frame.hdr.abi_version = ESHKOL_SCENE_ABI_VERSION;
    frame.hdr.dpr = 1.0f;
    frame.hdr.frame_epoch = 1ULL;
    frame.hdr.viewport_w = 32u;
    frame.hdr.viewport_h = 32u;
    frame.hdr.node_count = 1u;

    frame.node.kind = ESCENE_ROUNDED_QUAD;
    frame.node.bounds[0] = 4.0f;
    frame.node.bounds[1] = 4.0f;
    frame.node.bounds[2] = 24.0f;
    frame.node.bounds[3] = 24.0f;
    frame.node.color_rgba[0] = 1.0f;
    frame.node.color_rgba[1] = 0.0f;
    frame.node.color_rgba[2] = 0.0f;
    frame.node.color_rgba[3] = 1.0f;

    /* 1. Valid submission rasterizes into confined [16..48, 16..48] region */
    EshkolSceneRasterStats stats;
    memset(&stats, 0, sizeof(stats));
    eshkol_os_k56_status_t st = eshkol_os_compositor_submit_scene_v1(
        &comp, &rw_surf, &frame, sizeof(frame), 0x00112233u, &stats);
    if (st != ESHKOL_K56_OK) {
        fprintf(stderr, "FAIL: valid submit_scene_v1 returned %d\n", (int)st);
        return 1;
    }
    /* Pixel inside quad (16+16, 16+16) should be red; outside surface (0,0) untouched */
    uint32_t center_px = 0;
    if (eshkol_os_compositor_read_pixel(&comp, &rw_surf, 32u, 32u, &center_px) != ESHKOL_K56_OK ||
        (center_px & 0x00FF0000u) == 0u) {
        fprintf(stderr, "FAIL: expected red pixel at (32,32), got 0x%08x\n", center_px);
        return 1;
    }
    if (fb[0] != 0u) {
        fprintf(stderr, "FAIL: surface confinement violated at fb[0]=0x%08x\n", fb[0]);
        return 1;
    }

    /* 2. Negative control: read-only surface traps capability violation */
    if (eshkol_os_compositor_submit_scene_v1(
            &comp, &ro_surf, &frame, sizeof(frame), 0x00000000u, NULL) != ESHKOL_COMP_ERR_RO_TRAP) {
        fprintf(stderr, "FAIL: read-only surface did not trap\n");
        return 1;
    }

    /* 3. Negative control: oversized viewport traps bounds violation */
    frame.hdr.viewport_w = 48u;
    if (eshkol_os_compositor_submit_scene_v1(
            &comp, &rw_surf, &frame, sizeof(frame), 0x00000000u, NULL) != ESHKOL_COMP_ERR_BOUNDS) {
        fprintf(stderr, "FAIL: oversized viewport did not trap bounds\n");
        return 1;
    }

    printf("PASS: os_k5_scene_bridge_test\n");
    return 0;
}
