/* Per-module, in-memory guest files. Only roots created by this instance enter the registry. */
(function () {
  var workspaces = new Map();
  function relative(name) {
    if (typeof name !== 'string' || !name || /[\0\\]/.test(name) || name[0] === '/') {
      throw new Error('invalid relative guest file name');
    }
    var components = [];
    name.split('/').forEach(function (part) {
      if (!part || part === '.') return;
      if (part === '..') {
        if (!components.length) throw new Error('guest path leaves the workspace');
        components.pop();
      } else components.push(part);
    });
    if (!components.length) throw new Error('guest file name resolves to the root');
    return components.join('/');
  }
  function contents(value) {
    if (typeof value === 'string') return new TextEncoder().encode(value);
    if (ArrayBuffer.isView(value))
      return new Uint8Array(value.buffer, value.byteOffset, value.byteLength).slice();
    if (value instanceof ArrayBuffer) return new Uint8Array(value).slice();
    throw new Error('guest files must contain text or bytes');
  }
  function equalBytes(a, b) {
    return a && a.length === b.length && a.every(function (n, i) { return n === b[i]; });
  }
  function sync(root) {
    var state = workspaces.get(root), incoming = new Map();
    Object.entries(Module['eshkolFiles'] || {}).forEach(function (entry) {
      var key = relative(entry[0]);
      if (incoming.has(key)) throw new Error('duplicate guest path: ' + key);
      incoming.set(key, contents(entry[1]));
    });
    incoming.forEach(function (bytes, key) {
      if (equalBytes(state.imports.get(key), bytes)) return;
      var target = root + '/' + key;
      FS.mkdirTree(target.slice(0, target.lastIndexOf('/')));
      FS.writeFile(target, bytes);
    });
    state.imports.forEach(function (original, key) {
      if (incoming.has(key)) return;
      var target = root + '/' + key;
      if (FS.analyzePath(target).exists && equalBytes(original, FS.readFile(target))) FS.unlink(target);
    });
    state.imports = incoming;
  }
  function release(root) {
    var state = workspaces.get(root);
    if (!state || state.active) return false;
    FS.unmount(root);
    FS.rmdir(root);
    workspaces.delete(root);
    return true;
  }
  function publish() {
    var roots = Array.from(workspaces.keys());
    Module['eshkolGuestWorkspaces'] = roots;
    var config = Module['eshkolGuestFilesystem'];
    if (config && typeof config === 'object') config.workspaces = roots.slice();
  }
  Module['eshkolGuestFS'] = {
    create: function (root) {
      workspaces.forEach(function (state, oldRoot) {
        if (!state.active && !state.retained) release(oldRoot);
      });
      FS.mkdir(root);
      try {
        FS.mount(MEMFS, {}, root);
      } catch (error) {
        FS.rmdir(root);
        throw error;
      }
      workspaces.set(root, {active: true, retained: false, imports: new Map()});
      try {
        sync(root);
      } catch (error) {
        workspaces.get(root).active = false;
        release(root);
        throw error;
      }
      publish();
    },
    close: function (root) {
      var state = workspaces.get(root);
      if (state) state.active = false;
    },
    syncProject: function () {
      workspaces.forEach(function (state, root) { if (state.active) sync(root); });
    },
    read: function (root, name) {
      if (!workspaces.has(root)) throw new Error('unknown guest workspace');
      return FS.readFile(root + '/' + relative(name)).slice();
    },
    retain: function (root) {
      var state = workspaces.get(root);
      if (!state) return false;
      state.retained = true;
      return true;
    },
    release: function (root) {
      var removed = release(root);
      if (removed) publish();
      return removed;
    }
  };
}());
