'use strict';

// Shared contract for the raw Node embedder and the public browser entry point.
async function checkProductGuestFiles(open, invoke, reference, publicDefaults) {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  function sameBytes(actual, expected, name) {
    check(actual.length === expected.length && actual.every((b, i) => b === expected[i]), name);
  }
  function mustRefuse(operation, name) {
    try { operation(); } catch { return; }
    throw new Error(name);
  }

  const denied = await open(publicDefaults ? {eshkolGuestFilesystem: false} : {});
  const checkDenial = '(if (guard (e (#t #t)) (write-file "private.txt" "denied") #f) #t (error "unexpected write"))';
  check(await invoke(denied, 'run_program', checkDenial) === 0, 'denial must be catchable');
  check((denied.eshkolGuestWorkspaces || []).length === 0, 'disabled module created a workspace');

  const vm = await open(publicDefaults ? {} : {eshkolGuestFilesystem: true});
  const run = source => invoke(vm, 'run_program', source);
  const evaluate = source => invoke(vm, 'repl_eval', source);
  const files = vm.eshkolGuestFS;
  const latest = () => vm.eshkolGuestWorkspaces.at(-1);
  const text = (root, name) => new TextDecoder().decode(files.read(root, name));
  check(await run('(begin (write-file "out.txt" "new") (append-file "out.txt" "-data"))') === 0, 'write/append');
  const first = latest();
  check(text(first, 'out.txt') === 'new-data' && files.retain(first), 'read and retain');
  check(await run('(write-file "second.txt" "isolated")') === 0, 'second workspace write');
  const second = latest();
  check(second !== first, 'workspaces overlap');
  mustRefuse(() => files.read(second, 'out.txt'), 'file visible in second workspace');
  check(text(first, 'out.txt') === 'new-data' && files.release(first), 'release retained workspace');
  mustRefuse(() => files.read(first, 'out.txt'), 'released root visible');

  vm.eshkolFiles = {'input.txt': 'original', 'raw.bin': Uint8Array.of(0, 255, 42)};
  await invoke(vm, 'repl_init');
  const session = latest();
  mustRefuse(() => files.read(second, 'second.txt'), 'expired workspace visible');
  await evaluate('(write-file "input.txt" "modified")');
  vm.eshkolFiles['nested/late.txt'] = 'later';
  files.syncProject();
  check(text(session, 'input.txt') === 'modified' && text(session, 'nested/late.txt') === 'later', 'live import');
  sameBytes(files.read(session, 'raw.bin'), [0, 255, 42], 'binary import');
  mustRefuse(() => files.read(session, '../unrelated.txt'), 'relative path escaped');
  await evaluate('(let ((p (open-output-file "port.txt"))) (display "port-data" p) (close-output-port p))');
  check(text(session, 'port.txt') === 'port-data', 'port output');
  await evaluate('(begin (define value (make-tensor (list 2 2) 1.25)) (onnx-export-tensor "model.onnx" value))');
  sameBytes(files.read(session, 'model.onnx'), reference, 'ONNX file differs from native serializer');
  return 'PASS: guest text, binary, port, late imports, workspace lifetime and native ONNX bytes';
}

if (typeof module === 'object' && module.exports) module.exports = checkProductGuestFiles;
