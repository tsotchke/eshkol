#include <assert.h>
#include <stdint.h>
#include <string.h>

#include "../../lib/backend/eskb_writer.c"
#include "../../lib/backend/eskb_reader.c"

int main(void) {
    EskbInstr code[] = {{0, 0}};
    EskbConst constant = {.type = ESKB_CONST_INT64, .as.i = 7};
    EskbFunctionDef function = {
        .name = "main", .n_params = 0, .n_locals = 2, .n_upvalues = 0,
        .code = code, .code_len = 1, .code_base = 0};
    const char* names[] = {"answer", "boxed"};
    uint8_t boxed[] = {0, 1};
    const char* path = "/private/tmp/eskb-environment-metadata-test.eskb";
    assert(eskb_write_file_with_functions_and_env(
               path, &constant, 1, &function, 1, NULL, names, boxed, 2) == 0);

    EskbModule module;
    assert(eskb_load_file(path, &module) == 0);
    assert(module.n_env == 2);
    assert(strcmp(module.env_names[0], "answer") == 0);
    assert(strcmp(module.env_names[1], "boxed") == 0);
    assert(module.env_boxed[0] == 0 && module.env_boxed[1] == 1);
    eskb_module_free(&module);
    return 0;
}
