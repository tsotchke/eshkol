'use strict';
const fs = require('node:fs');
const path = require('node:path');
const checkProductGuestFiles = require('./product_guest_files_contract.js');

async function main() {
  const loader = path.resolve(process.argv[2]);
  const createModule = require(loader);
  const reference = fs.readFileSync(process.argv[3]);
  const open = options => createModule({
    locateFile: file => path.join(path.dirname(loader), file),
    print() {}, printErr() {}, ...options
  });
  function invoke(vm, name, ...args) {
    const resultType = name === 'run_program' ? 'number' : name === 'repl_eval' ? 'string' : null;
    return vm.ccall(name, resultType, args.map(() => 'string'), args);
  }
  console.log(await checkProductGuestFiles(open, invoke, reference, false));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
