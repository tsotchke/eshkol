/* Bytecode declares the version whose features its code uses.
 *
 * A string or symbol literal longer than one packed piece is built with the
 * packed-append native ids, which a build that predates them has no handler
 * for. A file whose code uses one declares ESKB_VERSION_PACKED_APPEND; a file
 * that uses none keeps declaring ESKB_VERSION, so older builds go on reading
 * it. A file that claims the older version while using the newer ids is
 * refused, as an older build would refuse the newer version outright.
 *
 * The writer is exercised directly: a whole compiled program carries the
 * desktop prelude, which has literals of its own, so it says nothing about
 * which feature a given program needs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The writer and the reader keep their instruction, constant and module types
 * to themselves, so this test is built the way lib/backend/eshkol_asm.c is
 * built: it includes both translation units and uses the real types. */
#include "../../lib/backend/eskb_writer.c"
#include "../../lib/backend/eskb_reader.c"

enum { OP_CONST = 1, OP_HALT = 36, OP_NATIVE_CALL = 37 };

static int write_program(const char* path, int use_append) {
    EskbInstr code[6];
    int n = 0;
    code[n].op = OP_CONST;    code[n++].operand = 0;
    code[n].op = OP_CONST;    code[n++].operand = 0;
    code[n].op = OP_NATIVE_CALL;
    code[n++].operand = use_append ? ESHKOL_VM_PACKED_APPEND_FID_BASE + 1
                                   : ESHKOL_VM_PACKED_STRING_FID_BASE + 1;
    code[n].op = OP_HALT;     code[n++].operand = 0;
    EskbConst constants[1];
    memset(constants, 0, sizeof(constants));
    constants[0].type = ESKB_CONST_INT64;
    constants[0].as.i = 8;
    return eskb_write_file(path, code, n, constants, 1, path);
}

static unsigned version_of(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char head[8];
    size_t got = fread(head, 1, sizeof(head), f);
    fclose(f);
    if (got != sizeof(head)) return 0;
    return (unsigned)head[4] | ((unsigned)head[5] << 8) |
           ((unsigned)head[6] << 16) | ((unsigned)head[7] << 24);
}

static int set_version(const char* path, unsigned version) {
    FILE* f = fopen(path, "r+b");
    if (!f) return 0;
    unsigned char bytes[4] = {(unsigned char)version, (unsigned char)(version >> 8),
                              (unsigned char)(version >> 16), (unsigned char)(version >> 24)};
    int ok = fseek(f, 4, SEEK_SET) == 0 && fwrite(bytes, 1, 4, f) == 4;
    fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : ".";
    char plain[1024], appended[1024];
    snprintf(plain, sizeof(plain), "%s/packed_plain.eskb", dir);
    snprintf(appended, sizeof(appended), "%s/packed_appended.eskb", dir);

    if (write_program(plain, 0) != 0 || write_program(appended, 1) != 0) {
        fprintf(stderr, "FAIL: could not write the bytecode\n");
        return 1;
    }
    if (version_of(plain) != (unsigned)ESKB_VERSION) {
        fprintf(stderr, "FAIL: code without a packed append declared version %u, expected %u\n",
                version_of(plain), (unsigned)ESKB_VERSION);
        return 1;
    }
    if (version_of(appended) != (unsigned)ESKB_VERSION_PACKED_APPEND) {
        fprintf(stderr, "FAIL: code with a packed append declared version %u, expected %u\n",
                version_of(appended), (unsigned)ESKB_VERSION_PACKED_APPEND);
        return 1;
    }
    EskbModule mod;
    if (eskb_load_file(appended, &mod) != 0) {
        fprintf(stderr, "FAIL: version %u bytecode did not load\n",
                (unsigned)ESKB_VERSION_PACKED_APPEND);
        return 1;
    }
    eskb_module_free(&mod);
    /* The checksum covers the payload, not the header, so claiming the older
     * version leaves an otherwise valid file. The loader must still refuse it:
     * that version does not cover the ids its code uses. */
    if (!set_version(appended, (unsigned)ESKB_VERSION)) {
        fprintf(stderr, "FAIL: could not rewrite the version field\n");
        return 1;
    }
    if (eskb_load_file(appended, &mod) == 0) {
        eskb_module_free(&mod);
        fprintf(stderr, "FAIL: bytecode claiming version %u while using version %u ids loaded\n",
                (unsigned)ESKB_VERSION, (unsigned)ESKB_VERSION_PACKED_APPEND);
        return 1;
    }
    /* And an older build's rule -- an unknown version outright -- still holds. */
    if (!set_version(appended, (unsigned)ESKB_VERSION_MAX + 1u)) {
        fprintf(stderr, "FAIL: could not rewrite the version field\n");
        return 1;
    }
    if (eskb_load_file(appended, &mod) == 0) {
        eskb_module_free(&mod);
        fprintf(stderr, "FAIL: bytecode declaring an unknown version loaded\n");
        return 1;
    }
    printf("PASS: bytecode declares the version its native ids need, and a stale claim is refused\n");
    return 0;
}
