#include "model_io_atomic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char* path = "/tmp/eshkol_pair_ckpt_test.eskm";
    const char* manifest = "/tmp/eshkol_pair_ckpt_test.eskm.manifest";
    const char payload[] = "ESKM-v1-weights-0123456789abcdef";
    const size_t payload_len = sizeof(payload) - 1u;

    remove(path);
    remove(manifest);

    /* 1. Valid atomic pair publish + verify */
    if (!eshkol_atomic_checkpoint_pair_publish(path, payload, payload_len, "step=42\n")) {
        fprintf(stderr, "FAIL: atomic pair publish failed\n");
        return 1;
    }
    size_t verified_len = 0;
    uint32_t verified_crc = 0;
    if (!eshkol_atomic_checkpoint_pair_verify(path, &verified_len, &verified_crc) ||
        verified_len != payload_len ||
        verified_crc != eshkol_checkpoint_crc32(payload, payload_len)) {
        fprintf(stderr, "FAIL: atomic pair verify failed on valid pair\n");
        return 1;
    }

    /* 2. Negative control: 1-byte corruption in payload must be refused */
    FILE* f = fopen(path, "r+b");
    if (!f) return 1;
    fseek(f, 0, SEEK_SET);
    fputc('X', f);
    fclose(f);
    if (eshkol_atomic_checkpoint_pair_verify(path, NULL, NULL)) {
        fprintf(stderr, "FAIL: corrupted payload was not refused\n");
        return 1;
    }

    /* 3. Negative control: orphan payload (missing manifest) must be refused */
    if (!eshkol_atomic_checkpoint_pair_publish(path, payload, payload_len, NULL)) return 1;
    remove(manifest);
    if (eshkol_atomic_checkpoint_pair_verify(path, NULL, NULL)) {
        fprintf(stderr, "FAIL: orphan payload without manifest was not refused\n");
        return 1;
    }

    /* 4. Negative control: orphan manifest (missing payload) must be refused */
    if (!eshkol_atomic_checkpoint_pair_publish(path, payload, payload_len, NULL)) return 1;
    remove(path);
    if (eshkol_atomic_checkpoint_pair_verify(path, NULL, NULL)) {
        fprintf(stderr, "FAIL: orphan manifest without payload was not refused\n");
        return 1;
    }

    remove(path);
    remove(manifest);
    printf("PASS: model_io_atomic_pair_test\n");
    return 0;
}
