#include <stdio.h>
#include <stdlib.h>

#include "../../inc/eshkol/backend/vm.h"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    FILE* f = fopen(argv[1], "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char* bytes = (unsigned char*)malloc((size_t)n);
    if (!bytes || fread(bytes, 1, (size_t)n, f) != (size_t)n) return 4;
    fclose(f);
    EshkolVmHandle* h = eshkol_vm_load_chunk(bytes, (size_t)n);
    free(bytes);
    if (!h) return 5;
    int rc = eshkol_vm_run(h);
    eshkol_vm_release_chunk(h);
    return rc == 0 ? 0 : 6;
}
