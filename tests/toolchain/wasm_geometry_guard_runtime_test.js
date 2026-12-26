const fs = require('fs');
const vm = require('vm');

const geometry = [
    1, 4, 8, 4, 8, 0, 1, 2, 4,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    16, 8, 0, 1, 2, 8, 4,
];

for (const [path, className] of [
    ['web/eshkol-repl.js', 'EshkolRepl'],
    ['site/static/eshkol-runtime.js', 'EshkolRuntime'],
]) {
    const source = fs.readFileSync(path, 'utf8') + `\nthis.__TestClass = ${className};`;
    const context = {
        console, WebAssembly, TextEncoder, TextDecoder, Map, Set, Uint8Array, DataView,
        document: { body: {} }, window: {}, globalThis: null,
    };
    context.globalThis = context;
    vm.runInNewContext(source, context, { filename: path });

    const instance = new context.__TestClass();
    const check = instance.createImports().env.eshkol_wasm_abi_check;
    check(...geometry);

    let fired = false;
    try {
        check(...geometry.slice(0, 2), 9, ...geometry.slice(3));
    } catch (error) {
        fired = /object ABI mismatch/.test(error.message) &&
                /objectHeaderSize/.test(error.message);
    }
    if (!fired) throw new Error(`${path}: wrong geometry did not throw`);
    console.log(`${path}: geometry guard PASS`);

    // ADR-0012 Stage 6: exercise ABI v2 (32B header, subtype@6, size@0, align 16)
    // consSlot + listReverseTagged + 32B header overlap guard at runtime.
    const geometryV2 = [
        2, 4, 32, 16, 16, 6, 7, 0xffffffff, 0,
        4, 8, 16, 24,
        16, 8, 0, 1, 2, 8, 4,
    ];
    const instV2 = new context.__TestClass();
    instV2.memory = new WebAssembly.Memory({ initial: 4 });
    instV2._exactPrepared = true;
    instV2._heapFloor = 4096;
    instV2._bumpPtr = 4096;
    const envV2 = instV2.createImports().env;
    envV2.eshkol_wasm_abi_check(...geometryV2);
    if (instV2._abiVersion !== 2) throw new Error(`${path}: v2 handshake did not set _abiVersion=2`);

    const arena = 64;
    const c2 = envV2.arena_allocate_cons_with_header(arena);
    const c1 = envV2.arena_allocate_cons_with_header(arena);
    if (c1 % 16 !== 0 || c2 % 16 !== 0) throw new Error(`${path}: v2 cons payload not 16B aligned`);
    envV2.arena_tagged_cons_set_int64(c2, 0, 20n, 1);
    envV2.arena_tagged_cons_set_null(c2, 1);
    envV2.arena_tagged_cons_set_int64(c1, 0, 10n, 1);
    envV2.arena_tagged_cons_set_ptr(c1, 1, BigInt(c2), 8);

    const headBox = 1024;
    const outBox = 1056;
    const dv = new DataView(instV2.memory.buffer);
    dv.setUint8(headBox, 8);
    dv.setBigUint64(headBox + 8, BigInt(c1), true);
    envV2.eshkol_list_reverse_tagged(arena, headBox, outBox);
    const revHead = Number(dv.getBigUint64(outBox + 8, true));
    const firstVal = envV2.arena_tagged_cons_get_int64(revHead, 0);
    const revNext = Number(envV2.arena_tagged_cons_get_ptr(revHead, 1));
    const secondVal = envV2.arena_tagged_cons_get_int64(revNext, 0);
    if (firstVal !== 20n || secondVal !== 10n) {
        throw new Error(`${path}: v2 list reverse returned [${firstVal}, ${secondVal}] instead of [20, 10]`);
    }

    // Overlap falsifier inside the 32B v2 header [c1 - 24, c1 - 8) (outside 8B v1 header):
    let overlapCaught = false;
    try {
        envV2.eshkol_list_reverse_tagged(arena, headBox, c1 - 24);
    } catch (err) {
        overlapCaught = /overlaps an input cons cell/.test(err.message);
    }
    if (!overlapCaught) {
        throw new Error(`${path}: v2 list reverse failed to catch overlap with 32B header at c1-24`);
    }

    // Symbol interning under ABI v2: must write a 32-byte header (subtype@6=10,
    // payload_size@0=len+1) and return a 16-byte-aligned canonical pointer.
    const symNamePtr = 2048;
    const symBytes = new TextEncoder().encode('eshkol-sym-v2');
    new Uint8Array(instV2.memory.buffer).set(symBytes, symNamePtr);
    new Uint8Array(instV2.memory.buffer)[symNamePtr + symBytes.length] = 0;
    const symPtr1 = envV2.eshkol_intern_symbol_lookup(symNamePtr);
    const symPtr2 = envV2.eshkol_intern_symbol_lookup(symNamePtr);
    if (symPtr1 !== symPtr2) throw new Error(`${path}: v2 symbol interning not canonical`);
    if (symPtr1 % 16 !== 0) throw new Error(`${path}: v2 symbol payload not 16B aligned`);
    const dvSym = new DataView(instV2.memory.buffer);
    if (dvSym.getUint8(symPtr1 - 32 + 6) !== 10) {
        throw new Error(`${path}: v2 symbol header subtype@6=${dvSym.getUint8(symPtr1 - 32 + 6)}, expected 10`);
    }
    if (dvSym.getUint32(symPtr1 - 32 + 0, true) !== symBytes.length + 1) {
        throw new Error(`${path}: v2 symbol header size@0=${dvSym.getUint32(symPtr1 - 32 + 0, true)}, expected ${symBytes.length + 1}`);
    }
    console.log(`${path}: ABI v2 consSlot + listReverseTagged + 32B overlap + symbol interning PASS`);
}
