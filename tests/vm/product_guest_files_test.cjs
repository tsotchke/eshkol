'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function main() {
  const loader = path.resolve(process.argv[2]), create = require(loader);
  const reference = fs.readFileSync(path.resolve(process.argv[3])), base = path.dirname(loader);
  const options = {locateFile: file => path.join(base, file), print: () => {}, printErr: () => {}};
  const denied = await create({...options});
  assert.equal(denied.ccall('run_program', 'number', ['string'],
    ['(guard (e (#t #t)) (write-file "private.txt" "denied"))']), 0);
  assert.equal((denied.eshkolGuestWorkspaces || []).length, 0);

  const vm = await create({...options, eshkolGuestFilesystem: true});
  const run = source => vm.ccall('run_program', 'number', ['string'], [source]);
  const evaluate = source => vm.ccall('repl_eval', 'string', ['string'], [source]);
  const files = vm.eshkolGuestFS, last = () => vm.eshkolGuestWorkspaces.at(-1);
  const read = (workspace, file) => Buffer.from(files.read(workspace, file));
  assert.equal(run('(begin (write-file "out.txt" "new") (append-file "out.txt" "-data"))'), 0);
  const first = last(); assert.equal(read(first, 'out.txt').toString(), 'new-data');
  assert(files.retain(first));
  assert.equal(run('(write-file "second.txt" "isolated")'), 0);
  const second = last(); assert.notEqual(second, first);
  assert.throws(() => files.read(second, 'out.txt'));
  assert.equal(read(first, 'out.txt').toString(), 'new-data');
  assert(files.release(first));
  assert.throws(() => files.read(first, 'out.txt'));

  vm.eshkolFiles = {'input.txt':'original', 'raw.bin':Uint8Array.from([0, 255, 42])};
  vm.ccall('repl_init', null, [], []);
  const session = last();
  assert.throws(() => files.read(second, 'second.txt'));
  evaluate('(write-file "input.txt" "modified")');
  vm.eshkolFiles['nested/late.txt'] = 'later';
  files.syncProject();
  assert.equal(read(session, 'input.txt').toString(), 'modified');
  assert.equal(read(session, 'nested/late.txt').toString(), 'later');
  assert.deepEqual([...read(session, 'raw.bin')], [0, 255, 42]);
  assert.throws(() => files.read(session, '../unrelated.txt'));
  evaluate('(let ((p (open-output-file "port.txt"))) (display "port-data" p) (close-output-port p))');
  assert.equal(read(session, 'port.txt').toString(),'port-data');
  evaluate('(begin (define export-fixture (make-tensor (list 2 2) 1.25)) (onnx-export-tensor "model.onnx" export-fixture))');
  assert.deepEqual(read(session,'model.onnx'), reference);
  console.log('PASS: guest text, binary, port, late imports, workspace lifetime and native ONNX bytes');
}
main().catch(error => { console.error(error);process.exitCode=1; });
