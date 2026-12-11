#!/usr/bin/env node
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const bytes = fs.readFileSync(process.argv[2]);
const expected = ["9", "18", "63", "3", "19", "10", "24", "20", "2080", "2145"];
(async () => {
    for (const [file, name] of [['web/eshkol-repl.js', 'EshkolRepl'],
                               ['site/static/eshkol-runtime.js', 'EshkolRuntime']]) {
        const output = [];
        const context = {console: {...console, log: (...v) => output.push(v.join(' '))},
            WebAssembly, TextEncoder, TextDecoder, Map, Set, Uint8Array, DataView,
            ArrayBuffer, document: {body: {}}, window: {}};
        context.globalThis = context;
        vm.runInNewContext(fs.readFileSync(path.join(root, file), 'utf8') +
                           `\nthis.Runtime=${name};`, context);
        const rt = new context.Runtime();
        rt.prepareWasm(bytes);
        const imports = rt.createImports();
        const counts = new Set();
        const allocateClosure = imports.env.arena_allocate_closure_with_header;
        imports.env.arena_allocate_closure_with_header = (...args) => {
            counts.add(Number(BigInt(args[2]) & 0xffffffffn));
            return allocateClosure(...args);
        };
        const {instance} = await WebAssembly.instantiate(bytes, imports);
        if (rt.setInstance) rt.setInstance(instance);
        instance.exports.main(0, 0);
        assert.deepEqual(output.map(x => x.trim()).filter(Boolean), expected,
            `${file}: fixed, variadic, apply and capture-boundary values`);
        for (const n of [0, 1, 3, 64, 65])
            assert.ok(counts.has(n), `${file}: actual ${n}-capture closure exercised`);

        // The closure object's metadata word: the argument count occupies bits
        // 8-23 and two bytes of the object, and the HoTT type id starts at bit
        // 24. A procedure of 300 parameters is the case that needs both bytes.
        const memory = rt.memory || rt._importedMemory || instance.exports.memory;
        const view = () => new DataView(memory.buffer);
        const arity = 300, hottId = 0xabcd, returnType = 1;
        const info = BigInt(returnType) | (BigInt(arity) << 8n) | (BigInt(hottId) << 24n);
        const wide = allocateClosure(0, 0x1234n, 0n, 0n, info, 0n);
        assert.equal(view().getUint8(wide + 32), returnType, `${file}: closure return type`);
        assert.equal(view().getUint8(wide + 33), arity & 0xff, `${file}: arity low byte`);
        assert.equal(view().getUint8(wide + 35), arity >> 8, `${file}: arity high byte`);
        assert.equal(view().getUint32(wide + 36, true), hottId, `${file}: HoTT type id`);

        // A transfer record a guard discarded must be cleared, or the lite
        // runtime would run a transfer queued by frames that are gone.
        const slot = imports.env.eshkol_tail_transfer_slot();
        const dv = view();
        dv.setUint32(slot, 1, true);
        dv.setUint32(slot + 4, 7, true);
        dv.setUint32(slot + 8, 0x4321, true);
        dv.setUint32(slot + 12, 0x8765, true);
        imports.env.eshkol_tail_transfer_reset();
        for (const offset of [0, 4, 8, 12]) {
            assert.equal(view().getUint32(slot + offset, true), 0,
                `${file}: transfer record byte ${offset} cleared`);
        }
        console.log(`PASS: ${file}: ten compiled WASM closure value checks, the`
            + ` closure metadata layout and the transfer-record reset`);
    }
})().catch(error => {console.error(error); process.exitCode = 1;});
