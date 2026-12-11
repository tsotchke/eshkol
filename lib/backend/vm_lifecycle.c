/**
 * @file vm_lifecycle.c
 * @brief VM instance lifecycle (vm_create/vm_free) and the hand-assembled
 *        test-program helpers used by vm_tests.c.
 *
 * These are the entry points around the interpreter rather than part of it,
 * so they live beside vm_run.c instead of inside it.
 *
 */

/** @brief Mnemonic names for the first 38 base opcodes, indexed by opcode
 *         value, used by the test-program bytecode disassembler/printer
 *         below (extended opcodes beyond OP_NATIVE_CALL are not covered). */
static const char* opnames[] = {
    "NOP","CONST","NIL","TRUE","FALSE","POP","DUP",
    "ADD","SUB","MUL","DIV","MOD","NEG","ABS",
    "EQ","LT","GT","LE","GE","NOT",
    "GETL","SETL","GETUP","SETUP",
    "CLOSURE","CALL","TCALL","RET",
    "JUMP","JIF","LOOP",
    "CONS","CAR","CDR","NULLP",
    "PRINT","HALT","NATIVE"
};

/** @brief Append one bytecode instruction (@p op, @p operand) to @p vm's
 *         fixed-size (4096-instruction) test-program code buffer. */
static void emit(VM* vm, uint8_t op, int32_t operand) {
    if (vm->code_len >= 4096) return;
    vm->code[vm->code_len++] = (Instr){op, operand};
}

/* vm_create's code-buffer failure path uses the same complete teardown as the
 * normal owner, including the growable exception-handler array. */
void vm_free(VM* vm);

/** @brief Allocate and vm_init() a fresh VM instance with a 4096-instruction
 *         code buffer, for use by hand-assembled test programs (see
 *         vm_tests.c). */
VM* vm_create(void) {
    VM* vm = (VM*)calloc(1, sizeof(VM));
    if (!vm) return NULL;
    vm_init(vm);
    if (!vm->frames) { vm_free(vm); return NULL; }
    vm->code = (Instr*)calloc(4096, sizeof(Instr));
    if (!vm->code) { vm_free(vm); return NULL; }
    return vm;
}
/** @brief Release all resources owned by @p vm (open regex handles,
 *         dlopen'd libraries, the heap's arena, and the code buffer) and
 *         free @p vm itself. */
void vm_free(VM* vm) {
    if (vm && vm->open_uvs) {  /* SW-190 open-upvalue table */
        free(vm->open_uvs);
        vm->open_uvs = NULL;
        vm->n_open_uvs = vm->cap_open_uvs = 0;
    }
    if (!vm) return;
    vm_llmem_destroy(&vm->llmem);
    vm_coroutine_destroy(vm);
    vm_regex_free_all(vm);
    vm_dlopen_close_all(vm);
    vm_guest_filesystem_dispose(&vm->host_policy, &vm->guest_filesystem);
    for (int i = 0; i < vm->n_handlers; ++i)
        vm_release_handler(&vm->handler_stack[i]);
    free(vm->handler_stack);
    vm->handler_stack = NULL;
    vm->handler_cap = 0;
    vm->n_handlers = 0;
    free(vm->wind_stack);
    vm->wind_stack = NULL;
    vm->wind_cap = 0;
    vm->n_winds = 0;
    free(vm->parameter_bindings);
    vm->parameter_bindings = NULL;
    vm->parameter_binding_cap = 0;
    vm->n_parameter_bindings = 0;
    heap_destroy(&vm->heap);
    free(vm->code);
    free(vm->constants);
    free(vm->frames);
    vm->constants = NULL;
    vm->const_cap = 0;
    /* The pooled Adam states themselves are VM-lifetime global-arena
     * allocations released by heap_destroy() above; only the pool's own
     * index array is a host allocation this function owns. */
    free(vm);
}
