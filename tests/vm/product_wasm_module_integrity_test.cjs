'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function main() {
  const loader = path.resolve(process.argv[2]);
  const open = require(loader);
  const dir = path.dirname(loader);
  const bytes = fs.readFileSync(path.join(dir, 'eshkol-vm-modules.js'));
  const options = data => ({
    eshkolModulePackBytes: data,
    locateFile: name => path.join(dir, name),
    print: () => {}, printErr: () => {}
  });
  const first = await open(options(bytes));
  assert(Object.isFrozen(first.eshkolModulePack));
  assert.equal(typeof first.eshkolModulePack['core/sblc.esk'], 'string');

  const damaged = Buffer.from(bytes);
  damaged[damaged.length - 1] ^= 1;
  await assert.rejects(() => open(options(damaged)), /integrity mismatch/);
  const subsequent = await open(options(bytes));
  assert.equal(subsequent.eshkolModulePack['core/sblc.esk'],
               first.eshkolModulePack['core/sblc.esk']);
  console.log('PASS: each browser VM verifies its supplied library bytes');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
