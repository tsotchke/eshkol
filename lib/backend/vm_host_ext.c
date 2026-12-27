/* Included by the VM unity after the native value, port and logic helpers. */

enum {
    VM_HOST_FID_FIRST = 2700,
    VM_HOST_FID_LIMIT = 2800
};

static void vm_host_raise(VM *vm, VmHostResult result) {
    vm_raise_error_msg(vm, result.code == VM_HOST_ERR_CAPABILITY_DENIED ?
                       vm_host_refusal(result.capability).message : result.message);
}

static int vm_host_check(VM *vm, VmHostResult result) {
    if (result.code == VM_HOST_OK) return 1;
    vm_host_raise(vm, result);
    return 0;
}

static const VmHostPolicy *vm_host_policy(VM *vm) {
    return vm ? &vm->host_policy : NULL;
}

static const char *vm_host_path_text(VM *vm, Value value) {
    VmString *path = value.type == VAL_STRING ? vm_value_as_string(vm, value) : NULL;
    if (!path || memchr(path->data, '\0', (size_t)path->byte_len)) return NULL;
    return path->data;
}

static Value vm_host_box(VM *vm, int type, int value_type, void *object) {
    int32_t slot = object ? heap_alloc(&vm->heap) : -1;
    if (slot < 0) {
        vm_raise_error_msg(vm, "host operation allocation failed");
        return NIL_VAL;
    }
    vm->heap.objects[slot]->type = type;
    heap_note_object_type(&vm->heap, slot, type);
    vm->heap.objects[slot]->opaque.ptr = object;
    return (Value){.type = value_type, .as.ptr = slot};
}

typedef enum {
    VM_HOST_OPEN_RAISE,
    VM_HOST_OPEN_FALSE,
    VM_HOST_OPEN_NULL
} VmHostOpenFailure;

static void vm_host_open_port(VM *vm, const VmHostOps *ops, VmHostOpenMode mode,
                              int binary, VmHostOpenFailure failure) {
    const char *path = vm_host_path_text(vm, vm_pop(vm));
    FILE *file = NULL;
    VmHostResult result = ops->open(vm_host_policy(vm), path, mode, &file);
    if (result.code != VM_HOST_OK) {
        if (result.code != VM_HOST_ERR_CAPABILITY_DENIED && failure != VM_HOST_OPEN_RAISE)
            vm_push(vm, failure == VM_HOST_OPEN_FALSE ? BOOL_VAL(0) : NIL_VAL);
        else
            vm_host_raise(vm, result);
        return;
    }
    VmPort *port = vm_alloc(&vm->heap.regions, sizeof(*port));
    if (port) {
        memset(port, 0, sizeof(*port));
        port->kind = VM_PORT_FILE;
        port->dir = mode == VM_HOST_OPEN_READ ? VM_PORT_INPUT : VM_PORT_OUTPUT;
        port->is_open = 1;
        port->file = file;
        Value value = vm_host_box(vm, HEAP_PORT, VAL_PORT, port);
        if (value.type == VAL_PORT) {
            vm->heap.objects[value.as.ptr]->opaque.subtype = binary;
            vm_push(vm, value);
            return;
        }
    } else {
        vm_raise_error_msg(vm, "host port allocation failed");
    }
    fclose(file);
}

static VmPort *vm_host_port(VM *vm, Value value, VmPortDir direction) {
    VmPort *port = vm_native_absent(value) ?
        vm_current_port(vm, direction == VM_PORT_OUTPUT) : vm_value_as_port(vm, value);
    if (!port || !port->is_open || port->dir != direction) {
        vm_raise_error_msg(vm, direction == VM_PORT_INPUT ?
                           "expected an open input port" : "expected an open output port");
        return NULL;
    }
    return port;
}

static void vm_host_read_string(VM *vm, VmPort *port, Value count) {
    if (count.type != VAL_INT || count.as.i < 0 || count.as.i >= INT_MAX) {
        vm_raise_error_msg(vm, "read-string: expected a nonnegative byte count");
        return;
    }

    /* The native lowering reads bytes. Grow only as data arrives so a
     * short input paired with a large count needs little arena space. */
    int length = 0, capacity = 0, limit = (int)count.as.i;
    char *buffer = NULL;
    while (length < limit) {
        int byte = vm_port_read_byte(port);
        if (byte < 0) break;
        if (length == capacity) {
            int next = capacity == 0 ? (limit < 256 ? limit : 256) :
                       capacity > limit / 2 ? limit : 2 * capacity;
            char *storage = vm_alloc(&vm->heap.regions, (size_t)next);
            if (!storage) {
                vm_raise_error_msg(vm, "read-string: allocation failed");
                return;
            }
            if (length) memcpy(storage, buffer, (size_t)length);
            buffer = storage;
            capacity = next;
        }
        buffer[length++] = (char)byte;
    }
    if (length == 0) vm_push(vm, (Value){.type = VAL_EOF});
    else vm_push(vm, vm_string_value(vm, buffer, length));
}

static void vm_host_read_bytevector(VM *vm, const Value args[4]) {
    Value port_value = args[1], start = args[2], end = args[3];
    VmBytevector *bytes = vm_value_as_bytevector(vm, args[0]);
    if (!bytes || (!vm_native_absent(start) && start.type != VAL_INT) ||
        (!vm_native_absent(end) && end.type != VAL_INT)) {
        vm_raise_error_msg(vm, "read-bytevector!: expected a bytevector and exact indices");
        return;
    }
    int64_t lo = vm_native_absent(start) ? 0 : start.as.i;
    int64_t hi = vm_native_absent(end) ? bytes->len : end.as.i;
    if (lo < 0 || hi < lo || hi > bytes->len) {
        vm_raise_error_msg(vm, "read-bytevector!: index out of range");
        return;
    }
    VmPort *port = vm_host_port(vm, port_value, VM_PORT_INPUT);
    if (!port) return;
    int64_t i = lo;
    for (; i < hi; i++) {
        int byte = vm_port_read_u8(port);
        if (byte < 0) break;
        bytes->data[i] = (uint8_t)byte;
    }
    vm_push(vm, i == lo && lo != hi ? (Value){.type = VAL_EOF} : INT_VAL(i - lo));
}

static void vm_host_read_file(VM *vm, FILE *file) {
    char *buffer = NULL;
    size_t capacity = 0, length = 0;
    char block[4096];
    size_t count;
    while ((count = fread(block, 1, sizeof(block), file)) != 0) {
        if (count > (size_t)INT_MAX - 1 - length) break;
        size_t required = length + count;
        if (required > capacity) {
            capacity = capacity > ((size_t)INT_MAX - 1) / 2 ?
                       (size_t)INT_MAX - 1 : 2 * capacity;
            if (capacity < required) capacity = required;
            char *storage = vm_alloc(&vm->heap.regions, capacity);
            if (!storage) break;
            if (length) memcpy(storage, buffer, length);
            buffer = storage;
        }
        memcpy(buffer + length, block, count);
        length = required;
    }
    int complete = count == 0 && !ferror(file);
    if (fclose(file) != 0) complete = 0;
    vm_push(vm, complete ? vm_string_value(vm, buffer ? buffer : "", (int)length) : NIL_VAL);
}

typedef struct {
    VM *vm;
    Value entries;
    int omit_dots;
} VmHostDirectory;

static int vm_host_collect_name(void *context, const char *name, size_t length) {
    VmHostDirectory *directory = context;
    if (length >= INT_MAX) return 0;
    if (directory->omit_dots && (strcmp(name, ".") == 0 || strcmp(name, "..") == 0))
        return 1;
    Value string = vm_string_value(directory->vm, name, (int)length);
    if (string.type != VAL_STRING) return 0;
    directory->entries = vm_cons_value(directory->vm, string, directory->entries);
    return directory->entries.type == VAL_PAIR;
}

static void vm_host_file(VM *vm, const VmHostOps *ops, int fid) {
    Value content = fid == 2716 || fid == 2717 ? vm_pop(vm) : NIL_VAL;
    const char *path = vm_host_path_text(vm, vm_pop(vm));
    if (fid == 2725 || fid == 2752) {
        VmHostDirectory directory = {vm, NIL_VAL, fid == 2752};
        VmHostResult result = ops->list(vm_host_policy(vm), path, vm_host_collect_name, &directory);
        if (result.code == VM_HOST_ERR_IO ||
            (result.code == VM_HOST_ERR_INVALID && fid == 2752)) {
            vm_push(vm, NIL_VAL);
        } else if (vm_host_check(vm, result)) {
            Value entries = directory.entries;
            if (fid == 2752) {
                Value reversed = NIL_VAL;
                while (entries.type == VAL_PAIR) {
                    HeapObject *cell = vm->heap.objects[entries.as.ptr];
                    Value next = cell->cons.cdr;
                    cell->cons.cdr = reversed;
                    reversed = entries;
                    entries = next;
                }
                entries = reversed;
            }
            vm_push(vm, entries);
        }
    } else if (fid >= 2719) {
        static const VmHostPathOp operations[] = {
            VM_HOST_PATH_DELETE, VM_HOST_PATH_READABLE, VM_HOST_PATH_WRITABLE,
            VM_HOST_PATH_DIRECTORY, VM_HOST_PATH_MKDIR, VM_HOST_PATH_RMDIR
        };
        int answer = 0;
        VmHostPathOp op = fid == 2751 ? VM_HOST_PATH_EXISTS :
                          fid == 2753 ? VM_HOST_PATH_DELETE : operations[fid - 2719];
        VmHostResult result = ops->path(vm_host_policy(vm), path, op, &answer);
        if ((result.code == VM_HOST_ERR_INVALID && (fid == 2751 || fid == 2753)) ||
            vm_host_check(vm, result))
            vm_push(vm, fid == 2753 ? NIL_VAL : BOOL_VAL(answer));
    } else {
        VmHostOpenMode mode = fid == 2715 ? VM_HOST_OPEN_READ :
                              fid == 2716 ? VM_HOST_OPEN_WRITE : VM_HOST_OPEN_APPEND;
        VmString *string = content.type == VAL_STRING ? vm_value_as_string(vm, content) : NULL;
        /* Keep the target intact when the content is invalid. Authorization
         * still takes precedence over argument details on a closed host. */
        if (fid != 2715 && !string) {
            if (vm_host_check(vm, ops->authorize(vm_host_policy(vm), VM_HOST_FILE_WRITE)))
                vm_raise_error_msg(vm, "expected a string for file content");
            return;
        }
        FILE *file = NULL;
        VmHostResult result = ops->open(vm_host_policy(vm), path, mode, &file);
        if (result.code == VM_HOST_ERR_IO) {
            vm_push(vm, BOOL_VAL(0));
        } else if (vm_host_check(vm, result)) {
            if (fid == 2715) {
                vm_host_read_file(vm, file);
                return;
            }
            size_t length = (size_t)string->byte_len;
            int complete = fwrite(string->data, 1, length, file) == length;
            if (fclose(file) != 0) complete = 0;
            vm_push(vm, BOOL_VAL(complete));
        }
    }
}

static int vm_host_args(VM *vm, Value list, Value *args, int capacity) {
    int count = 0;
    while (list.type != VAL_NIL) {
        if (count == capacity || list.type != VAL_PAIR ||
            !is_heap_type(vm, list, HEAP_CONS)) return -1;
        const HeapObject *cell = vm->heap.objects[list.as.ptr];
        args[count++] = cell->cons.car;
        list = cell->cons.cdr;
    }
    return count;
}

/* The return list is in KB insertion order, as with ordinary kb-query. */
static void vm_host_query_prefix(VM *vm) {
    Value pattern = vm_pop(vm), kb_value = vm_pop(vm), datum;
    if (vm_kb_extract_fact_datum(vm, pattern, &datum)) pattern = datum;
    VmFact *pat = vm_logic_fact_from_datum(vm, pattern, 0);
    VmKnowledgeBase *kb = is_heap_type(vm, kb_value, HEAP_KB) ?
        vm->heap.objects[kb_value.as.ptr]->opaque.ptr : NULL;
    Value result = NIL_VAL;
    if (kb && pat) {
        VmRegionStack *regions = &vm->heap.regions;
        VmSubstitution *empty = vm_make_substitution(regions, 8);
        if (!empty) {
            vm_raise_error_msg(vm, "kb-query-prefix: allocation failed");
            return;
        }
        for (int i = kb->n_facts; i-- > 0;) {
            const VmFact *fact = kb->facts[i];
            if (!fact || pat->arity > fact->arity) continue;
            if (pat->predicate && fact->predicate && pat->predicate != fact->predicate &&
                strcmp((const char *)(uintptr_t)pat->predicate,
                       (const char *)(uintptr_t)fact->predicate) != 0) continue;
            VmSubstitution *subst = empty;
            for (int j = 0; j < pat->arity && subst; j++)
                subst = vm_unify(regions, &pat->args[j], &fact->args[j], subst);
            if (!subst) continue;
            Value entry = vm_host_box(vm, HEAP_SUBST, VAL_SUBST, subst);
            if (entry.type != VAL_SUBST) return;
            result = vm_cons_value(vm, entry, result);
            if (result.type != VAL_PAIR) return;
        }
    }
    vm_push(vm, result);
}

/* ESKB v2 uses native-endian fields of specified widths. Heap payloads are
 * length-prefixed text, so no serialized address is ever dereferenced. */
enum {
    VM_HOST_KB_CHAR = 4,
    VM_HOST_KB_STRING = 1,
    VM_HOST_KB_SYMBOL = 10,
    VM_HOST_KB_BIGNUM = 11,
    VM_HOST_KB_NULL_POINTER = 255
};

static int vm_host_kb_read(FILE *file, void *out, size_t size) {
    return size == 0 || fread(out, 1, size, file) == size;
}

static int vm_host_kb_arg(VM *vm, FILE *file, Value *out, VmValue *term) {
    uint8_t tag, flags;
    if (!vm_host_kb_read(file, &tag, 1) || !vm_host_kb_read(file, &flags, 1)) return 0;
    (void)flags;
    if (tag == VM_VAL_HEAP_PTR) {
        uint8_t subtype;
        uint32_t length;
        if (!vm_host_kb_read(file, &subtype, 1) ||
            !vm_host_kb_read(file, &length, sizeof(length)) ||
            length > 16u * 1024u * 1024u) return 0;
        if (subtype == VM_HOST_KB_NULL_POINTER) {
            if (length != 0) return 0;
            *out = NIL_VAL;
        } else if (subtype == VM_HOST_KB_STRING || subtype == VM_HOST_KB_SYMBOL ||
                   subtype == VM_HOST_KB_BIGNUM) {
            char *text = vm_alloc(&vm->heap.regions, (size_t)length + 1);
            if (!text || !vm_host_kb_read(file, text, length) ||
                memchr(text, '\0', length)) return 0;
            text[length] = '\0';
            if (subtype == VM_HOST_KB_BIGNUM) {
                size_t start = length && text[0] == '-' ? 1 : 0;
                if (start == length) return 0;
                for (size_t i = start; i < length; i++)
                    if (text[i] < '0' || text[i] > '9') return 0;
                *out = vm_host_box(vm, HEAP_BIGNUM, VAL_BIGNUM,
                                   bignum_from_string(&vm->heap.regions, text));
                if (out->type != VAL_BIGNUM) return 0;
            } else {
                *out = vm_logic_value_from_text(vm, text, subtype == VM_HOST_KB_STRING ?
                                                VM_TERM_KIND_STRING : VM_TERM_KIND_SYMBOL);
                if (out->type != VAL_STRING && out->type != VAL_SYMBOL) return 0;
            }
        } else {
            return 0;
        }
    } else {
        uint64_t payload;
        int64_t integer;
        double number;
        if (!vm_host_kb_read(file, &payload, sizeof(payload))) return 0;
        switch (tag) {
        case VM_VAL_NULL: *out = NIL_VAL; break;
        case VM_VAL_INT64:
            memcpy(&integer, &payload, sizeof(integer));
            *out = INT_VAL(integer);
            break;
        case VM_VAL_DOUBLE:
            memcpy(&number, &payload, sizeof(number));
            *out = FLOAT_VAL(number);
            break;
        case VM_VAL_BOOL: *out = BOOL_VAL(payload != 0); break;
        case VM_HOST_KB_CHAR:
            if (payload > 0x10ffff || (payload >= 0xd800 && payload <= 0xdfff)) return 0;
            *out = (Value){.type = VAL_CHAR, .as.i = (int64_t)payload};
            break;
        case VM_VAL_LOGIC_VAR:
            *term = vm_val_null();
            term->type = VM_VAL_LOGIC_VAR;
            term->data.ptr_val = payload;
            *out = vm_logic_value_from_term(vm, term, 0);
            return 1;
        default: return 0;
        }
    }
    *term = vm_logic_term_from_value(vm, *out, 0);
    return 1;
}

static VmKnowledgeBase *vm_host_kb_decode(VM *vm, FILE *file) {
    uint32_t header[4];
    if (!vm_host_kb_read(file, header, sizeof(header)) ||
        header[0] != UINT32_C(0x45534b42) || header[1] != 2) return NULL;
    VmKnowledgeBase *kb = vm_make_kb(&vm->heap.regions);
    if (!kb) return NULL;
    for (uint32_t i = 0; i < header[2]; i++) {
        uint32_t length, arity;
        char name[256];
        if (!vm_host_kb_read(file, &length, sizeof(length)) || length >= sizeof(name) ||
            !vm_host_kb_read(file, name, length) || memchr(name, '\0', length) ||
            !vm_host_kb_read(file, &arity, sizeof(arity)) || arity > 4096) return NULL;
        name[length] = '\0';
        Value pred = vm_logic_value_from_text(vm, name, VM_TERM_KIND_SYMBOL);
        if (pred.type != VAL_SYMBOL) return NULL;
        VmString *text = vm_value_as_string(vm, pred);
        const char *predicate = length ? vm_logic_intern_text(text->data, (int)length,
                                                             VM_TERM_KIND_SYMBOL) : NULL;
        if (length && !predicate) predicate = text->data;
        VmValue *terms = arity ? vm_alloc(&vm->heap.regions, arity * sizeof(*terms)) : NULL;
        Value *values = arity ? vm_alloc(&vm->heap.regions, arity * sizeof(*values)) : NULL;
        if (arity && (!terms || !values)) return NULL;
        for (uint32_t j = 0; j < arity; j++)
            if (!vm_host_kb_arg(vm, file, &values[j], &terms[j])) return NULL;
        Value datum = NIL_VAL;
        for (uint32_t j = arity; j-- > 0;) {
            datum = vm_cons_value(vm, values[j], datum);
            if (datum.type != VAL_PAIR) return NULL;
        }
        if (length) {
            datum = vm_cons_value(vm, pred, datum);
            if (datum.type != VAL_PAIR) return NULL;
        }
        VmFact *fact = vm_make_fact_obj(&vm->heap.regions, (uint64_t)(uintptr_t)predicate,
                                       terms, (int)arity);
        if (!fact) return NULL;
        fact->has_datum = datum.type == VAL_PAIR;
        fact->datum_ptr = fact->has_datum ? datum.as.ptr : -1;
        int old_count = kb->n_facts;
        vm_kb_assert(&vm->heap.regions, kb, fact);
        if (kb->n_facts == old_count) return NULL;
    }
    return kb;
}

/* The legacy VM saver emitted process-local addresses. Emit the same v2
 * format as the native saver so the two normal entry points interoperate. */
static int vm_host_kb_write(FILE *file, const void *data, size_t size) {
    return !file || size == 0 || fwrite(data, 1, size, file) == size;
}

static int vm_host_kb_write_text(FILE *file, const char *text, size_t limit) {
    size_t length = strlen(text);
    if (length > limit) return 0;
    uint32_t count = (uint32_t)length;
    return vm_host_kb_write(file, &count, sizeof(count)) &&
           vm_host_kb_write(file, text, count);
}

static int vm_host_kb_write_arg(VM *vm, FILE *file, const VmValue *term) {
    uint8_t tag = term->type, flags = 0;
    uint64_t payload = 0;
    const char *text = NULL;
    uint8_t subtype = 0;
    switch (tag) {
    case VM_VAL_NULL:
        break;
    case VM_VAL_INT64:
    case VM_VAL_BOOL:
    case VM_VAL_LOGIC_VAR:
        payload = (uint64_t)term->data.int_val;
        break;
    case VM_VAL_DOUBLE:
        memcpy(&payload, &term->data.double_val, sizeof(payload));
        break;
    case VM_VAL_HEAP_PTR:
        if (term->flags == VM_TERM_KIND_STRING || term->flags == VM_TERM_KIND_SYMBOL) {
            text = (const char *)(uintptr_t)term->data.ptr_val;
            if (!text) return 0;
            subtype = term->flags == VM_TERM_KIND_STRING ?
                      VM_HOST_KB_STRING : VM_HOST_KB_SYMBOL;
        } else if (term->flags == VM_TERM_KIND_OPAQUE) {
            unsigned vm_type = (unsigned)(term->data.ptr_val >> 32);
            int32_t slot = (int32_t)(uint32_t)term->data.ptr_val;
            if (vm_type == VAL_CHAR) {
                tag = VM_HOST_KB_CHAR;
                payload = (uint32_t)term->data.ptr_val;
                break;
            }
            if (vm_type != VAL_BIGNUM || !is_valid_heap_ptr(vm, slot) ||
                vm->heap.objects[slot]->type != HEAP_BIGNUM) return 0;
            /* Validation needs no text allocation; the VM bignum is already
             * a valid exact integer. */
            text = file ? bignum_to_string(&vm->heap.regions,
                                       vm->heap.objects[slot]->opaque.ptr) : "";
            if (!text) return 0;
            subtype = VM_HOST_KB_BIGNUM;
        } else {
            return 0;
        }
        break;
    default:
        return 0;
    }
    if (!vm_host_kb_write(file, &tag, 1) || !vm_host_kb_write(file, &flags, 1)) return 0;
    if (text) {
        return vm_host_kb_write(file, &subtype, 1) &&
               vm_host_kb_write_text(file, text, 16u * 1024u * 1024u);
    }
    return vm_host_kb_write(file, &payload, sizeof(payload));
}

static int vm_host_kb_encode(VM *vm, FILE *file, const VmKnowledgeBase *kb) {
#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
    const uint32_t kb_abi = 2u;
#else
    const uint32_t kb_abi = 1u;
#endif
    uint32_t header[] = {UINT32_C(0x45534b42), 2, (uint32_t)kb->n_facts, kb_abi};
    if (!vm_host_kb_write(file, header, sizeof(header))) return 0;
    for (int i = 0; i < kb->n_facts; i++) {
        const VmFact *fact = kb->facts[i];
        if (!fact || fact->arity < 0 || fact->arity > 4096) return 0;
        const char *name = fact->predicate ? (const char *)(uintptr_t)fact->predicate : "";
        uint32_t arity = (uint32_t)fact->arity;
        if (!vm_host_kb_write_text(file, name, 255) ||
            !vm_host_kb_write(file, &arity, sizeof(arity))) return 0;
        for (uint32_t j = 0; j < arity; j++)
            if (!vm_host_kb_write_arg(vm, file, &fact->args[j])) return 0;
    }
    return 1;
}

static void vm_host_kb_save(VM *vm, const VmHostOps *ops) {
    Value kb_value = vm_pop(vm);
    const char *path = vm_host_path_text(vm, vm_pop(vm));
    if (!vm_host_check(vm, ops->authorize(vm_host_policy(vm), VM_HOST_FILE_WRITE))) return;
    VmKnowledgeBase *kb = is_heap_type(vm, kb_value, HEAP_KB) ?
        vm->heap.objects[kb_value.as.ptr]->opaque.ptr : NULL;
    if (!path || !kb || !vm_host_kb_encode(vm, NULL, kb)) {
        vm_push(vm, BOOL_VAL(0));
        return;
    }
    FILE *file = NULL;
    VmHostResult result = ops->open(vm_host_policy(vm), path, VM_HOST_OPEN_WRITE, &file);
    if (result.code == VM_HOST_ERR_IO) {
        vm_push(vm, BOOL_VAL(0));
    } else if (vm_host_check(vm, result)) {
        int written = vm_host_kb_encode(vm, file, kb);
        if (fclose(file) != 0) written = 0;
        vm_push(vm, BOOL_VAL(written));
    }
}

static void vm_host_kb_load(VM *vm, const VmHostOps *ops) {
    const char *path = vm_host_path_text(vm, vm_pop(vm));
    FILE *file = NULL;
    VmHostResult result = ops->open(vm_host_policy(vm), path, VM_HOST_OPEN_READ, &file);
    if (result.code == VM_HOST_ERR_IO) {
        vm_push(vm, NIL_VAL);
    } else if (vm_host_check(vm, result)) {
        VmKnowledgeBase *kb = vm_host_kb_decode(vm, file);
        if (fclose(file) != 0) kb = NULL;
        if (kb) vm_push(vm, vm_host_box(vm, HEAP_KB, VAL_KB, kb));
        else if (!vm->error) vm_push(vm, NIL_VAL);
    }
}

static VmHostPrng *vm_host_random_state(VM *vm) {
    if (!vm->host_prng_initialized) {
        uint32_t seed;
        eshkol_seed_entropy(&seed, sizeof(seed));
        vm_host_prng_seed(&vm->host_prng, seed);
        vm->host_prng_initialized = 1;
    }
    return &vm->host_prng;
}

static void vm_host_tensor_random(VM *vm, const VmHostOps *ops, int fid) {
    Value dims = vm_pop(vm);
    Value high = fid == 2742 ? vm_pop(vm) : NIL_VAL;
    Value low = fid == 2742 ? vm_pop(vm) : NIL_VAL;
    if (fid == 2742 && (low.type != VAL_INT || high.type != VAL_INT ||
                       high.as.i <= low.as.i)) {
        vm_raise_error_msg(vm, "randint: high bound must be greater than low bound");
        return;
    }

    size_t rank = 0;
    Value cursor = dims;
    while (is_heap_type(vm, cursor, HEAP_CONS) && rank < (size_t)vm->heap.next_free) {
        rank++;
        cursor = vm->heap.objects[cursor.as.ptr]->cons.cdr;
    }
    if (rank == 0 || cursor.type != VAL_NIL || rank > INT_MAX ||
        rank > SIZE_MAX / sizeof(int64_t)) {
        vm_raise_error_msg(vm, fid == 2742 ? "randint requires at least 3 arguments\n" :
                           fid == 2743 ? "randn requires at least 1 argument\n" :
                           "rand requires at least 1 argument\n");
        return;
    }

    int64_t *shape = vm_alloc(&vm->heap.regions, rank * sizeof(*shape));
    if (!shape) {
        vm_raise_error_msg(vm, "random tensor shape allocation failed");
        return;
    }
    int64_t total = 1;
    for (size_t i = 0; i < rank; i++) {
        const HeapObject *cell = vm->heap.objects[dims.as.ptr];
        Value dimension = cell->cons.car;
        if (dimension.type != VAL_INT || dimension.as.i <= 0 ||
            total > INT64_MAX / dimension.as.i ||
            (uint64_t)total * (uint64_t)dimension.as.i > SIZE_MAX / sizeof(double)) {
            vm_raise_error_msg(vm, "random tensor dimensions must be positive integers in range");
            return;
        }
        total *= dimension.as.i;
        shape[i] = dimension.as.i;
        dims = cell->cons.cdr;
    }
    VmTensor *tensor = vm_tensor_new(&vm->heap.regions, shape, (int)rank);
    if (!tensor) {
        vm_raise_error_msg(vm, "random tensor allocation failed");
        return;
    }
    VmHostPrng *state = vm_host_random_state(vm);
    for (int64_t i = 0; i < total; i++) {
        if (fid == 2742) tensor->data[i] = (double)ops->integer(state, low.as.i, high.as.i);
        else if (fid == 2743) tensor->data[i] = ops->normal(state);
        else tensor->data[i] = ops->uniform(state);
    }
    vm_push(vm, vm_host_box(vm, HEAP_TENSOR, VAL_TENSOR, tensor));
}

static void vm_host_time(VM *vm, const VmHostOps *ops, int fid) {
    if (fid == 2737) {
        vm_push(vm, INT_VAL(VM_HOST_JIFFIES_PER_SECOND));
        return;
    }
    int64_t now;
    VmHostClock clock = fid == 2736 || fid == 2741 ? VM_HOST_MONOTONIC : VM_HOST_WALL;
    if (fid == 2741) {
        Value value = vm_pop(vm), start = vm_pop(vm);
        if (start.type != VAL_INT) {
            vm_raise_error_msg(vm, "time: expected an exact start jiffy");
            return;
        }
        if (!vm_host_check(vm, ops->clock(clock, &now))) return;
        /* Match the native timing line without exposing clock internals. */
        char line[64];
        int length = snprintf(line, sizeof(line), "time: %g ms\n",
                              (double)(((long double)now - start.as.i) / 1000000.0L));
        if (length > 0 && (size_t)length < sizeof(line))
            vm_port_write_bytes(vm_current_output(vm), line, length);
        vm_push(vm, value);
        return;
    }
    if (!vm_host_check(vm, ops->clock(clock, &now))) return;
    int64_t seconds = now / VM_HOST_JIFFIES_PER_SECOND;
    if (now < 0 && now % VM_HOST_JIFFIES_PER_SECOND) seconds--;
    switch (fid) {
    case 2736: vm_push(vm, INT_VAL(now)); break;
    case 2738: vm_push(vm, FLOAT_VAL((double)seconds)); break;
    case 2739: vm_push(vm, INT_VAL(seconds)); break;
    case 2740: vm_push(vm, FLOAT_VAL((double)(now / 1000) / 1000000.0)); break;
    }
}

static int vm_host_current_port_arity(VM *vm, Value parameter, int argc) {
    if (argc <= 1 || parameter.type != VAL_PARAMETER_OBJ) return 1;
    const char *message = NULL;
    if (vm->std_port_params[0].type == VAL_PARAMETER_OBJ &&
        vm->std_port_params[0].as.ptr == parameter.as.ptr)
        message = "current-input-port requires 0 or 1 arguments\n";
    else if (vm->std_port_params[1].type == VAL_PARAMETER_OBJ &&
             vm->std_port_params[1].as.ptr == parameter.as.ptr)
        message = "current-output-port requires 0 or 1 arguments\n";
    if (!message) return 1;
    vm_raise_error_msg(vm, message);
    return 0;
}

static void vm_host_optional(VM *vm, int fid) {
    static const struct {
        int fid, min, max;
        const char *arity;
    } forms[] = {
        {2708, 0, 1, "flush-output-port requires 0 or 1 arguments\n"},
        {2710, 0, 1, "u8-ready? requires 0 or 1 arguments\n"},
        {2711, 0, 1, "peek-char requires 0 or 1 arguments\n"},
        {2712, 0, 1, "peek-u8 requires 0 or 1 arguments\n"},
        {2713, 1, 2, "read-string requires 1 or 2 arguments\n"},
        {2714, 1, 4, "read-bytevector! requires 1 to 4 arguments\n"},
        {2731, 1, 2, "write-line requires 1 or 2 arguments\n"},
        {2732, 1, 2, "write-simple requires 1 or 2 arguments\n"},
        {2733, 1, 2, "write-shared requires 1 or 2 arguments\n"}
    };
    Value list = vm_pop(vm);
    Value args[4] = {{.type = VAL_VOID}, {.type = VAL_VOID},
                     {.type = VAL_VOID}, {.type = VAL_VOID}};
    for (size_t i = 0; i < sizeof(forms) / sizeof(forms[0]); i++) {
        if (forms[i].fid != fid) continue;
        int argc = vm_host_args(vm, list, args, forms[i].max);
        if (argc < forms[i].min) {
            vm_raise_error_msg(vm, forms[i].arity);
            return;
        }
        break;
    }

    if (fid == 2714) {
        vm_host_read_bytevector(vm, args);
        return;
    }
    int output = fid == 2708 || fid >= 2731;
    Value port_value = fid == 2713 || fid >= 2731 ? args[1] : args[0];
    VmPort *port = vm_host_port(vm, port_value, output ? VM_PORT_OUTPUT : VM_PORT_INPUT);
    if (!port) return;
    Value result = {.type = VAL_VOID};
    switch (fid) {
    case 2708:
        vm_port_flush(port);
        break;
    case 2710:
        /* Matches the native readiness convention for an open input port. */
        result = BOOL_VAL(1);
        break;
    case 2711:
    case 2712: {
        /* The native lowering peeks one byte for both procedures. */
        int ch = vm_port_peek_u8(port);
        result = ch < 0 ? (Value){.type = VAL_EOF} :
                 fid == 2711 ? (Value){.type = VAL_CHAR, .as.i = ch} : INT_VAL(ch);
        break;
    }
    case 2713:
        vm_host_read_string(vm, port, args[0]);
        return;
    case 2731: {
        VmString *str = args[0].type == VAL_STRING ? vm_value_as_string(vm, args[0]) : NULL;
        if (!str) {
            vm_raise_error_msg(vm, "write-line: expected a string");
            return;
        }
        const char *nul = memchr(str->data, '\0', (size_t)str->byte_len);
        vm_port_write_bytes(port, str->data, nul ? (int)(nul - str->data) : str->byte_len);
        vm_port_write_bytes(port, "\n", 1);
        break;
    }
    case 2732:
    case 2733:
        vm_write_value_port(vm, args[0], port, 1);
        break;
    }
    vm_push(vm, result);
}

static void vm_host_export_tensor(VM *vm, const VmHostOps *ops) {
    Value value = vm_pop(vm);
    const char *path = vm_host_path_text(vm, vm_pop(vm));
    if (!vm_host_check(vm, ops->authorize(vm_host_policy(vm), VM_HOST_FILE_WRITE))) return;
    VmTensor *tensor = is_heap_type(vm, value, HEAP_TENSOR) ?
        vm->heap.objects[value.as.ptr]->opaque.ptr : NULL;
    if (!path || !tensor || !tensor->total) {
        vm_push(vm, BOOL_VAL(0));
        return;
    }
    if (tensor->n_dims > 8) {
        vm_raise_error_msg(vm, "onnx-export-tensor: maximum supported rank is 8");
        return;
    }
    if (!tensor->owns_data) tensor = vm_tensor_copy(&vm->heap.regions, tensor);
    if (!tensor) {
        vm_push(vm, BOOL_VAL(0));
        return;
    }
    VmHostResult result = ops->export_tensor(vm_host_policy(vm), path, tensor->shape,
                                            tensor->n_dims, tensor->data, tensor->total);
    if (result.code == VM_HOST_ERR_IO || result.code == VM_HOST_ERR_INVALID)
        vm_push(vm, BOOL_VAL(0));
    else if (vm_host_check(vm, result)) vm_push(vm, BOOL_VAL(1));
}

static void vm_host_report_environment(VM *vm) {
    static const char *const names[] = {
        "+", "-", "*", "/", "=", "<",
        ">", "<=", ">=", "abs", "max", "min",
        "modulo", "remainder", "quotient", "floor", "ceiling", "truncate",
        "round", "exact?", "inexact?", "zero?", "positive?", "negative?",
        "number?", "integer?", "real?", "complex?", "exact->inexact", "inexact->exact",
        "exact", "inexact", "addr-of", "compiler-fence", "memory-fence", "null-ptr",
        "ptr->usize", "usize->ptr", "ptr-add", "atomic-load", "atomic-store!", "atomic-exchange!",
        "atomic-compare-exchange!", "atomic-fetch-add!", "atomic-fetch-sub!", "atomic-fetch-and!", "atomic-fetch-or!", "atomic-fetch-xor!",
        "target-intrinsic", "volatile-load", "volatile-store!", "exact-integer?", "square", "floor-quotient",
        "floor-remainder", "floor/", "truncate-quotient", "truncate-remainder", "truncate/", "number->string",
        "string->number", "sin", "cos", "tan", "exp", "log",
        "sqrt", "expt", "nan?", "infinite?", "finite?", "not",
        "boolean?", "boolean=?", "cons", "car", "cdr", "pair?",
        "null?", "list?", "list", "length", "append", "reverse",
        "map", "for-each", "filter", "list-copy", "list-set!", "assoc",
        "assv", "assq", "member", "memv", "memq", "caar",
        "cadr", "cdar", "cddr", "symbol?", "symbol->string", "string->symbol",
        "symbol=?", "char?", "char->integer", "integer->char", "char-upcase", "char-downcase",
        "char=?", "char<?", "char>?", "char<=?", "char>=?", "char-ci=?",
        "char-ci<?", "char-ci>?", "char-ci<=?", "char-ci>=?", "char-alphabetic?", "char-numeric?",
        "char-whitespace?", "char-upper-case?", "char-lower-case?", "char-foldcase", "digit-value", "string?",
        "string-length", "string-ref", "string-append", "substring", "string-copy", "string-copy!",
        "string->list", "list->string", "string=?", "string<?", "string>?", "string<=?",
        "string>=?", "string-ci=?", "string-ci<?", "string-ci>?", "string-ci<=?", "string-ci>=?",
        "string-foldcase", "string-for-each", "string-map", "vector?", "make-vector", "vector",
        "vector-length", "vector-ref", "vector-set!", "vector-copy!", "vector-copy", "vector-append",
        "vector-fill!", "vector->list", "list->vector", "vector-for-each", "vector-map", "procedure?",
        "apply", "map", "for-each", "call-with-current-continuation", "values", "call-with-values",
        "display", "newline", "write", "read", "open-input-file", "open-output-file",
        "open-output-file-append", "read-line", "read-string", "close-port", "close-input-port", "close-output-port",
        "eof-object?", "eof-object", "read-char", "peek-char", "char-ready?", "write-char",
        "write-string", "current-input-port", "current-output-port", "current-error-port", "input-port?", "output-port?",
        "port?", "textual-port?", "binary-port?", "open-input-string", "open-output-string", "get-output-string",
        "string-port?", "input-port-open?", "output-port-open?", "open-binary-input-file", "open-binary-output-file", "read-u8",
        "peek-u8", "write-u8", "read-bytevector", "write-bytevector", "read-bytevector!", "u8-ready?",
        "error", "with-exception-handler", "raise", "guard", "error-object?", "error-object-message",
        "error-object-irritants", "call/cc", "call-with-current-continuation", "dynamic-wind", "call-with-port", "call-with-input-file",
        "call-with-output-file", "with-input-from-file", "with-output-to-file", "write-shared", "write-simple", "delay",
        "force", "promise?", "make-promise", "rational?", "numerator", "denominator",
        "make-rational", "rationalize", "make-bytevector", "bytevector", "bytevector-length", "bytevector-u8-ref",
        "bytevector-u8-set!", "bytevector-copy", "bytevector-copy!", "bytevector-append", "bytevector?", "utf8->string",
        "string->utf8", "dequant-q4_0", "dequant-q8_0", "exit", "emergency-exit", "command-line",
        "getenv", "get-environment-variable", "file-exists?", "delete-file", "current-second", "current-jiffy",
        "jiffies-per-second", "features", "os-type", "os-arch", "hostname", "username",
        "cpu-count", "getpid", "home-directory", "sleep-ms", "executable-exists?", "executable-path",
        "monotonic-time-ms", "temp-directory", "prevent-sleep", "allow-sleep", "__arena-used", "current-timestamp",
        "current-time-ns", "format-iso8601", "parse-iso8601", "format-relative", "local-timezone-offset", "path-join",
        "path-dirname", "path-basename", "path-extname", "path-is-absolute?", "path-normalize", "realpath",
        "file-stat", "file-copy", "mkdir-recursive", "mkdtemp", "make-temp-file", "make-temp-dir",
        "directory-delete-recursive", "shell-quote", "fork", "execv", "process-spawn", "process-wait",
        "poll-fd", "tensor-save", "tensor-load", "file-chmod", "symlink-create", "symlink-read",
        "directory-walk", "mkstemp", "process-kill", "file-mtime", "file-atime", "file-lock",
        "file-unlock", "path-relative", "path-resolve", "glob-expand", "glob-match", "process-setpgid",
        "process-kill-tree", "process-spawn-pty", "process-read-nonblocking", "process-pid", "file-mmap", "file-munmap",
        "unix-socket-connect", "socket-send", "socket-recv", "socket-close", "term-set-scroll-region", "term-reset-scroll-region",
        "term-enable-mouse", "term-disable-mouse", "term-read-mouse-event", "term-enable-alternate-screen", "term-disable-alternate-screen", "term-clipboard-write",
        "term-clipboard-read", "term-hyperlink", "term-detect-capabilities", "term-bell", "fs-watch-native", "fs-watch-recursive",
        "fs-watch-poll", "fs-unwatch", "ansi-strip", "string-display-width", "string-truncate-display", "url-encode",
        "url-decode", "url-parse", "base64-encode-string", "base64-decode-string", "base64url-encode", "base64url-decode",
        "uuid-v4", "constant-time-equal?", "sha256-file", "regex-compile", "regex-free", "regex-match",
        "regex-match?", "regex-match-groups", "regex-split", "diff-lines", "fuzzy-match", "semver-parse",
        "semver-compare", "semver-satisfies?", "make-pipe", "fd-write", "make-line-reader", "line-reader-poll",
        "line-reader-close", "fd-close", "make-event-loop", "event-loop-add-fd!", "event-loop-remove-fd!", "event-loop-poll",
        "event-loop-close", "event-loop-backend", "make-coroutine", "coroutine-resume", "coroutine-raise", "coroutine-yield",
        "coroutine-status", "coroutine-release!", "current-coroutine", "coroutine?", "coroutine-stats", "make-lru-cache",
        "lru-get", "lru-set!", "lru-has?", "lru-delete!", "lru-clear!", "lru-size",
        "format", "_format-list", "http-server-create", "http-server-port", "http-server-accept", "http-server-respond",
        "http-server-close", "http-request", "websocket-connect", "websocket-send", "websocket-send-binary", "websocket-receive",
        "websocket-close", "compression-available", "deflate", "inflate", "gzip", "gunzip",
        "yoga-node-create", "yoga-node-set!", "yoga-node-add-child!", "yoga-node-calculate!", "yoga-node-get-computed", "yoga-node-free!",
        "ts-parser-new", "ts-parser-free", "ts-parse", "ts-tree-free", "ts-node-type", "ts-node-text",
        "ts-node-children", "ts-query-new", "ts-query-matches", "ts-query-free", "ts-available", "ts-tree-root",
        "http-set-proxy", "http-set-tls-client-cert", "display-error", "string-ends-with?", "string-index-of", "string-pad-left",
        "string-pad-right", "kb-save", "kb-load", "tensor-token-estimate", "fg-marginal", "fg-entropy",
        "kb-retract!", "make-substitution", "unify", "walk", "make-fact", "make-kb",
        "kb-assert!", "kb-query", "kb-query-prefix", "make-factor-graph", "fg-add-factor!", "fg-infer!",
        "free-energy", "expected-free-energy", "make-workspace", "ws-register!", "ws-step!", "make-dnc-memory",
        "dnc-content-address", "dnc-loc-address", "dnc-read", "dnc-write!", "dnc-alloc-weights", "dnc-read-grad",
        "dnc-memory?", "sdnc-program", "sdnc-run", "sdnc-weight-grad", "sdnc-params", "sdnc-set-params!",
        "sdnc-improve!", "sdnc?", "ad-tape-new", "ad-tape-release", "ad-tape-length", "ad-const",
        "ad-var", "ad-add", "ad-sub", "ad-mul", "ad-div", "ad-pow",
        "ad-sin", "ad-cos", "ad-exp", "ad-log", "ad-sqrt", "ad-neg",
        "ad-abs", "ad-relu", "ad-sigmoid", "ad-tanh", "ad-backward", "ad-gradient",
        "ad-gradient-of", "ad-node-value", "ad-value", "ad-value-of", "onnx-export-tensor", "logic-var?",
        "substitution?", "fact?", "kb?", "factor-graph?", "workspace?", "tensor?",
        "dual?", "fg-update-cpt!", "kb-count", "image-read", "image-write", "image-to-grayscale",
        "tensor-rect-fill!", "tensor-disk-fill!", "eval",
    };
    Value version[1];
    if (vm_host_args(vm, vm_pop(vm), version, 1) < 0) {
        vm_raise_error_msg(vm, "scheme-report-environment requires 0 or 1 arguments\n");
        return;
    }
    Value list = NIL_VAL;
    for (size_t i = sizeof(names) / sizeof(names[0]); i-- > 0;) {
        Value symbol = vm_logic_value_from_text(vm, names[i], VM_TERM_KIND_SYMBOL);
        if (symbol.type != VAL_SYMBOL) {
            vm_raise_error_msg(vm, "scheme-report-environment: allocation failed");
            return;
        }
        list = vm_cons_value(vm, symbol, list);
        if (list.type != VAL_PAIR) return;
    }
    vm_push(vm, list);
}

static int vm_host_dispatch(VM *vm, int fid) {
    /* Retain the original operand layouts for serialized callers. */
    switch (fid) {
    case 580: fid = 2726; break;
    case 581: fid = 2755; break;
    case 599: fid = 2751; break;
    case 600: fid = 2753; break;
    case 601: fid = 2752; break;
    case 1822: fid = 2754; break;
    case 1863: fid = 2750; break;
    case 1864: fid = 2749; break;
    case 1865: fid = 2748; break;
    case 2068: fid = 2746; break;
    case 2069: fid = 2747; break;
    }
    if (fid < VM_HOST_FID_FIRST || fid >= VM_HOST_FID_LIMIT) return 0;
    const VmHostOps *ops = vm->host_ops;
    switch (fid) {
    case 2700: case 2701: case 2702: case 2703: {
        Value value = vm_pop(vm);
        VmPort *port = vm_value_as_port(vm, value);
        int answer = 0;
        if (port && fid <= 2701) {
            int binary = vm->heap.objects[value.as.ptr]->opaque.subtype != 0;
            answer = fid == 2700 ? binary : !binary;
        } else if (port) {
            answer = port->is_open &&
                     port->dir == (fid == 2702 ? VM_PORT_INPUT : VM_PORT_OUTPUT);
        }
        vm_push(vm, BOOL_VAL(answer));
        break;
    }
    case 2704: case 2705:
        vm_push(vm, vm_std_port_parameter(vm, fid - 2704));
        break;
    case 2706: case 2707: {
        VmPort *port = vm_value_as_port(vm, vm_pop(vm));
        if (port && port->dir == (fid == 2706 ? VM_PORT_INPUT : VM_PORT_OUTPUT))
            vm_port_close(port);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2708: case 2710: case 2711: case 2712: case 2713: case 2714:
    case 2731: case 2732: case 2733:
        vm_host_optional(vm, fid);
        break;
    case 2709:
        vm_push(vm, (Value){.type = VAL_EOF});
        break;
    case 2715: case 2716: case 2717: case 2719: case 2720: case 2721:
    case 2722: case 2723: case 2724: case 2725: case 2751: case 2752: case 2753:
        vm_host_file(vm, ops, fid);
        break;
    case 2718:
        vm_host_open_port(vm, ops, VM_HOST_OPEN_APPEND, 0, VM_HOST_OPEN_FALSE);
        break;
    case 2726: case 2729:
        vm_host_open_port(vm, ops, VM_HOST_OPEN_READ, 0, VM_HOST_OPEN_RAISE);
        break;
    case 2727: case 2730:
        vm_host_open_port(vm, ops, VM_HOST_OPEN_WRITE, 0, VM_HOST_OPEN_RAISE);
        break;
    case 2728: {
        Value value = vm_pop(vm);
        VmPort *port = vm_value_as_port(vm, value);
        if (port && port->is_open) vm_push(vm, value);
        else vm_raise_error_msg(vm, "call-with-port: expected an open port");
        break;
    }
    case 2734:
        vm_host_export_tensor(vm, ops);
        break;
    case 2735:
        vm_host_report_environment(vm);
        break;
    case 2736: case 2737: case 2738: case 2739: case 2740: case 2741:
        vm_host_time(vm, ops, fid);
        break;
    case 2742: case 2743: case 2748:
        vm_host_tensor_random(vm, ops, fid);
        break;
    case 2744:
        vm_host_kb_load(vm, ops);
        break;
    case 2745:
        vm_host_query_prefix(vm);
        break;
    case 2746: case 2747:
        vm_host_open_port(vm, ops, fid == 2746 ? VM_HOST_OPEN_READ : VM_HOST_OPEN_WRITE, 1,
                          VM_HOST_OPEN_FALSE);
        break;
    case 2749: {
        Value seed = vm_pop(vm);
        if (seed.type == VAL_INT) {
            vm_host_prng_seed(&vm->host_prng, seed.as.i);
        } else if (seed.type == VAL_FLOAT && seed.as.f >= -0x1p63 && seed.as.f < 0x1p63) {
            vm_host_prng_seed(&vm->host_prng, (int64_t)seed.as.f);
        } else {
            vm_raise_error_msg(vm, "srand48: expected a finite number in int64 range");
            break;
        }
        vm->host_prng_initialized = 1;
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 2750:
        vm_push(vm, FLOAT_VAL(ops->uniform(vm_host_random_state(vm))));
        break;
    case 2754:
        vm_host_kb_save(vm, ops);
        break;
    case 2755:
        vm_host_open_port(vm, ops, VM_HOST_OPEN_WRITE, 0, VM_HOST_OPEN_NULL);
        break;
    default:
        vm_host_raise(vm, vm_host_refusal(VM_HOST_OS));
        break;
    }
    return 1;
}
