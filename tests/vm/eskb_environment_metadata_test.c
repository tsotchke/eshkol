#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../lib/backend/eskb_writer.c"
#include "../../lib/backend/eskb_reader.c"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    EskbInstr code[] = {{0, 0}};
    EskbConst constant = {.type = ESKB_CONST_INT64, .as.i = 7};
    EskbFunctionDef function = {
        .name = "main", .n_params = 0, .n_locals = 3, .n_upvalues = 0,
        .code = code, .code_len = 1, .code_base = 0};
    const char* names[] = {"answer", "boxed", "compiler temporary"};
    uint8_t flags[] = {0, ESKB_ENV_BOXED, ESKB_ENV_TEMPORARY};
    if (eskb_write_file_with_functions_and_env(argv[1], &constant, 1, &function, 1,
                                              NULL, names, flags, 3) != 0) return 1;
    EskbModule module;
    if (eskb_load_file(argv[1], &module) != 0) return 1;
    int ok = module.n_env == 3;
    for (int i = 0; ok && i < module.n_env; ++i) {
        ok = strcmp(module.env_names[i], names[i]) == 0 && module.env_flags[i] == flags[i];
    }
    eskb_module_free(&module);
    if (!ok) fprintf(stderr, "ESKB environment lost a binding or slot flag\n");
    return ok ? 0 : 1;
}
