// Host bindings for a cancellable Eshkol batch VM. Keep the module, heap,
// standard streams and callbacks inside one short-lived browser worker.
// No application data, user interface or test policy belongs in this ABI.
if (typeof document === "undefined") {
    function splitTopLevelForms(src) {
        const forms = [];
        let i = 0, n = src.length;
        while (i < n) {
            while (i < n) {
                const c = src[i];
                if (c === ';') { while (i < n && src[i] !== '\n') i++; }
                else if (/\s/.test(c)) { i++; }
                else break;
            }
            if (i >= n) break;
            const start = i;
            if (src[i] === '(' || src[i] === "'" || src[i] === '`' || src[i] === ',') {
                let depth = 0, inStr = false;
                while (i < n) {
                    const c = src[i];
                    if (inStr) { if (c === '\\') i++; else if (c === '"') inStr = false; }
                    else if (c === '"') inStr = true;
                    else if (c === ';') { while (i < n && src[i] !== '\n') i++; continue; }
                    else if (c === '(') depth++;
                    else if (c === ')') { depth--; if (depth <= 0) { i++; break; } }
                    else if (depth === 0 && /\s/.test(c)) break;
                    i++;
                }
            } else if (src[i] === ')') {
                i++;
            } else {
                while (i < n && !/[\s();]/.test(src[i])) i++;
            }
            if (i === start) i++;
            const f = src.slice(start, i).trim();
            if (f) forms.push(f);
        }
        return forms;
    }

    function countParenBalance(source) {
        let depth = 0, extraClose = 0, inStr = false, esc = false, inComment = false;
        const s = String(source || "");
        for (let i = 0; i < s.length; i++) {
            const ch = s[i];
            if (inComment) { if (ch === "\n") inComment = false; continue; }
            if (inStr) {
                if (esc) { esc = false; }
                else if (ch === "\\") { esc = true; }
                else if (ch === '"') { inStr = false; }
                continue;
            }
            if (ch === ";") { inComment = true; continue; }
            if (ch === '"') { inStr = true; continue; }
            if (ch === "(" || ch === "[") depth++;
            else if (ch === ")" || ch === "]") {
                if (depth > 0) depth--;
                else extraClose++;
            }
        }
        return { unclosed: depth, extraClose };
    }

    function formatFriendlyError(rawErr, source) {
        if (!rawErr || !rawErr.trim()) return "";
        const lines = rawErr.split("\n").map(l => l.trimEnd());
        const filtered = lines.filter(l =>
            l.trim() !== "" &&
            !/Failed to generate LLVM IR/i.test(l) &&
            !/^Error:\s*Execution error$/i.test(l.trim()) &&
            !/^WARNING:\s*unhandled:\s*\(\?\)$/i.test(l.trim())
        );
        const core = (filtered.length ? filtered : lines).join("\n").trim();
        const hints = [];
        const bal = countParenBalance(source);
        if (bal.unclosed > 0) {
            hints.push(`Hint: You have ${bal.unclosed} unclosed '(' — add ${bal.unclosed} closing ')' before running.`);
        } else if (bal.extraClose > 0) {
            hints.push(`Hint: You have ${bal.extraClose} extra closing ')' — remove or match them with an opening '('.`);
        }
        if (/\(\s*-\d+/.test(source || "")) {
            hints.push("Hint: Put a space between '-' and the number to subtract — write (- 3 ...) instead of (-3 ...). Without a space, -3 is read as a negative number literal.");
        } else if (/empty combination|cannot call \(\)/i.test(core)) {
            hints.push("Hint: Write '() (quoted) for the empty list. Unquoted () tries to call an empty expression.");
        } else if (/Cannot call an integer literal|not a procedure/i.test(core)) {
            hints.push("Hint: The first item after '(' must be a procedure name (like +, -, *, /, or define), not a number. To write a list as data, quote it like '(1 2 3).");
        } else if (/undefined variable|unbound/i.test(core)) {
            hints.push("Hint: Define that name with (define ...) first, check spelling, or quote it with 'name if you meant a literal symbol.");
        } else if (/wrong number of arguments|arity|too few arguments|too many arguments|expected \d+ arg/i.test(core)) {
            hints.push("Hint: Check the procedure's parameter list — the number of arguments passed doesn't match its (define (name ...)) signature.");
        } else if (/division by zero|divide by zero/i.test(core)) {
            hints.push("Hint: Guard your denominator against 0 before dividing (e.g. check (= d 0) in an if/cond branch).");
        } else if (/stack overflow|maximum call stack|timed out/i.test(core)) {
            hints.push("Hint: Your recursion may be missing or never reaching its base case — check the termination condition and recursive step.");
        } else if (bal.unclosed === 0 && bal.extraClose === 0 && /unexpected EOF|unmatched|expected '\)'|missing '\)'|unterminated list|expected closing parenthesis|incomplete Scheme datum/i.test(core)) {
            hints.push("Hint: Check for an unclosed string literal or mismatched parentheses.");
        }
        return hints.length ? core + "\n\n" + hints.join("\n") : core;
    }

    self.onmessage = async ({data}) => {
        const out = [], err = [];
        const maxBytes = data.maxBytes || 262144;
        const put = buffer => byte => {
            if (byte == null) return;
            if (buffer.length >= maxBytes) throw Error("Output limit exceeded");
            buffer.push(byte);
        };
        const decode = bytes => new TextDecoder().decode(Uint8Array.from(bytes));
        let status = -1, error = "";
        const tStart = performance.now();
        try {
            const io = {
                stdout: put(out), stderr: put(err),
                print: s => new TextEncoder().encode(s + "\n").forEach(put(out)),
                printErr: s => new TextEncoder().encode(s + "\n").forEach(put(err))
            };
            if (data.module) {
                // An Emscripten main program consumes stdin instead of source.
                importScripts(data.module);
                const input = new TextEncoder().encode(data.source);
                let cursor = 0;
                const base = new URL(data.module, self.location.href);
                const vm = await SchemeMachine({
                    ...io,
                    locateFile: file => new URL(file, base).href,
                    stdin: () => input[cursor++] ?? null
                });
                status = vm._main();
            } else if (data.source && data.source.startsWith(";;__ESHKOL_CHECK__\n")) {
                importScripts(data.vmScriptUrl || "/eshkol-vm.js");
                const raw = data.source;
                const part = (tag, nextTag) => {
                    const a = raw.indexOf(tag);
                    if (a < 0) return "";
                    const start = a + tag.length;
                    const b = nextTag ? raw.indexOf(nextTag, start) : raw.length;
                    return raw.slice(start, b < 0 ? raw.length : b).trim();
                };
                const beforeSrc = raw.includes(";;__AFTER__\n")
                    ? part(";;__BEFORE__\n", ";;__AFTER__\n")
                    : part(";;__BEFORE__\n", ";;__PROBE__\n");
                const afterSrc = part(";;__AFTER__\n", ";;__PROBE__\n");
                const probeSrc = part(";;__PROBE__\n", ";;__USER__\n");
                const userSrc = part(";;__USER__\n", null);
                let curOut = [], curErr = [];
                const repIo = {
                    stdout: put(curOut), stderr: put(curErr),
                    print: s => new TextEncoder().encode(s + "\n").forEach(put(curOut)),
                    printErr: s => new TextEncoder().encode(s + "\n").forEach(put(curErr))
                };
                const vm = await EshkolVM(repIo);
                // Load preceding chapter definitions silently (suppress cyclic return printing)
                for (const bf of splitTopLevelForms(beforeSrc)) {
                    curOut.length = 0; curErr.length = 0;
                    const isDef = /^\(\s*(?:define|define-syntax|require|import)\b/.test(bf);
                    const evalBf = isDef ? bf : `(begin ${bf} 0)`;
                    try { vm.ccall("repl_eval", "string", ["string"], [evalBf]); } catch (_) {}
                }
                const forms = splitTopLevelForms(userSrc);
                if (forms.length === 0) {
                    self.postMessage({
                        status: 1,
                        out: "",
                        err: "No Eshkol code to check yet — write your solution in the editor and click Check solution again."
                    });
                    return;
                }
                const isDefForm = f => /^\(\s*(define|define-syntax|define-record-type|require|import|set!|set-car!|set-cdr!)\b/.test(f);
                const hasDefines = forms.some(isDefForm);
                const hasAnswerCheck = forms.some(f => /^\(\s*answer\b/.test(f));
                const runProbe = Boolean(probeSrc && (hasDefines || hasAnswerCheck));
                const allOuts = [];
                let lastVal = "";
                let errText = "";
                status = 0;
                for (const f of forms) {
                    curOut.length = 0; curErr.length = 0;
                    const evalF = (runProbe && !isDefForm(f)) ? `(begin ${f} 0)` : f;
                    const ret = vm.ccall("repl_eval", "string", ["string"], [evalF]) || "";
                    const oStr = (decode(curOut) || ret).replace(/\n+$/, "");
                    const eStr = decode(curErr).trim();
                    if (eStr) { errText += eStr + "\n"; status = 1; break; }
                    if (oStr && !(isDefForm(f) && oStr === "()")) {
                        if (!(runProbe && !isDefForm(f) && oStr === "0")) {
                            allOuts.push(oStr);
                            const lines = oStr.split("\n");
                            lastVal = lines[lines.length - 1];
                        }
                    }
                }
                if (status === 0 && afterSrc && runProbe) {
                    const neededFromAfter = /([a-zA-Z_?!*+\-\/<>=][a-zA-Z0-9_?!*+\-\/<>=]*)/g;
                    const checkedAfter = new Set();
                    let needAfter = false, am;
                    while ((am = neededFromAfter.exec(probeSrc)) !== null) {
                        const sym = am[1];
                        if (checkedAfter.has(sym)) continue;
                        checkedAfter.add(sym);
                        const esc = sym.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
                        const defPat = new RegExp(`\\(\\s*define\\s+\\(?${esc}[\\s\\)]`);
                        if (defPat.test(afterSrc) && !defPat.test(beforeSrc) && !defPat.test(userSrc)) {
                            needAfter = true;
                            break;
                        }
                    }
                    if (needAfter) {
                        for (const af of splitTopLevelForms(afterSrc)) {
                            curOut.length = 0; curErr.length = 0;
                            const isDef = /^\(\s*(?:define|define-syntax|require|import)\b/.test(af);
                            const evalAf = isDef ? af : `(begin ${af} 0)`;
                            try { vm.ccall("repl_eval", "string", ["string"], [evalAf]); } catch (_) {}
                        }
                    }
                }
                let observed = lastVal;
                if (status === 0 && runProbe) {
                    // Identify procedures called in probeSrc that are not built-ins or in beforeSrc
                    const defRe = /\(\s*define\s+(?:\(\s*([^\s()]+)|([^\s()]+))/g;
                    const userDefNames = [];
                    for (const f of forms) {
                        const m = f.match(/^\(\s*define\s+\(\s*([^\s()]+)/) || f.match(/^\(\s*define\s+([^\s()]+)/);
                        if (m && m[1]) userDefNames.push(m[1]);
                    }
                    const beforeDefNames = new Set();
                    let bm;
                    while ((bm = defRe.exec(beforeSrc)) !== null) {
                        beforeDefNames.add(bm[1] || bm[2]);
                    }
                    const builtins = new Set([
                        "list","and","or","not","=","<",">","<=",">=","+","-","*","/",
                        "if","cond","else","let","let*","letrec","begin","lambda","define",
                        "set!","set-car!","set-cdr!","case","do","when","unless","delay","force","cons-stream",
                        "car","cdr","caar","cadr","cdar","cddr","cons","append","reverse","length",
                        "equal?","eq?","eqv?","null?","pair?","number?","symbol?","boolean?","zero?",
                        "map","filter","apply","quote","quasiquote","display","write","newline",
                        "abs","min","max","sqrt","expt","remainder","quotient","modulo","even?","odd?",
                        "floor","ceiling","round","truncate","exact->inexact","inexact->exact",
                        "sin","cos","tan","log","exp","atan","gcd","lcm","numerator","denominator",
                        "vector","vector-ref","vector-set!","make-vector","string-append","string=?"
                    ]);
                    // Strip quoted datum lists '(...) and `(...) before scanning for procedure calls
                    const stripQuoted = (s) => {
                        let out = "", i = 0, n = s.length, inStr = false;
                        while (i < n) {
                            const c = s[i];
                            if (inStr) {
                                out += c;
                                if (c === "\\" && i + 1 < n) { out += s[++i]; }
                                else if (c === "\"") inStr = false;
                                i++;
                            } else if (c === "\"") {
                                inStr = true; out += c; i++;
                            } else if ((c === "'" || c === "`") && i + 1 < n && s[i + 1] === "(") {
                                let d = 0; i++;
                                while (i < n) {
                                    if (s[i] === "\"") {
                                        i++;
                                        while (i < n && s[i] !== "\"") { if (s[i] === "\\") i++; i++; }
                                    } else if (s[i] === "(") d++;
                                    else if (s[i] === ")") { d--; if (d === 0) { i++; break; } }
                                    i++;
                                }
                                out += " '() ";
                            } else {
                                out += c; i++;
                            }
                        }
                        return out;
                    };
                    const probeUnquoted = stripQuoted(probeSrc);
                    // Collect local parameter names from (lambda (...) ...) and (let/let*/letrec ((v ...) ...) ...)
                    const localNames = new Set();
                    for (const lm of probeUnquoted.matchAll(/\(\s*lambda\s*\(([^()]*)\)/g)) {
                        for (const tok of lm[1].split(/\s+/)) if (tok && tok !== ".") localNames.add(tok);
                    }
                    const letStartRe = /\(\s*(?:let\*?|letrec)\s+(?:([a-zA-Z_?!*+\-\/<>=][a-zA-Z0-9_?!*+\-\/<>=]*)\s+)?\(/g;
                    let lm2;
                    while ((lm2 = letStartRe.exec(probeUnquoted)) !== null) {
                        if (lm2[1]) localNames.add(lm2[1]);
                        let idx = lm2.index + lm2[0].length;
                        let depth = 1;
                        while (idx < probeUnquoted.length && depth > 0) {
                            while (idx < probeUnquoted.length && /\s/.test(probeUnquoted[idx])) idx++;
                            if (probeUnquoted[idx] === ")") { depth--; idx++; break; }
                            if (probeUnquoted[idx] === "(") {
                                idx++;
                                while (idx < probeUnquoted.length && /\s/.test(probeUnquoted[idx])) idx++;
                                let ns = idx;
                                while (idx < probeUnquoted.length && !/[\s()]/.test(probeUnquoted[idx])) idx++;
                                const vname = probeUnquoted.slice(ns, idx);
                                if (vname) localNames.add(vname);
                                let bd = 1;
                                while (idx < probeUnquoted.length && bd > 0) {
                                    if (probeUnquoted[idx] === "(") bd++;
                                    else if (probeUnquoted[idx] === ")") bd--;
                                    idx++;
                                }
                            } else { idx++; }
                        }
                    }
                    const isBoundInVm = (sym) => {
                        curOut.length = 0; curErr.length = 0;
                        try {
                            const r = vm.ccall("repl_eval", "string", ["string"], [`(procedure? ${sym})`]) || "";
                            const e = decode(curErr).trim();
                            return !e && !/^ERROR:/i.test(r.trim());
                        } catch (_) { return false; }
                    };
                    const isProcInVm = (sym) => {
                        curOut.length = 0; curErr.length = 0;
                        try {
                            const r = (vm.ccall("repl_eval", "string", ["string"], [`(procedure? ${sym})`]) || "").trim();
                            const e = decode(curErr).trim();
                            return !e && r === "#t";
                        } catch (_) { return false; }
                    };
                    const callRe = /\(\s*([a-zA-Z_?!*+\-\/<>=][a-zA-Z0-9_?!*+\-\/<>=]*)/g;
                    const probeRequiredFns = [];
                    const missingFns = [];
                    let cm;
                    while ((cm = callRe.exec(probeUnquoted)) !== null) {
                        const fn = cm[1];
                        if (!builtins.has(fn) && !beforeDefNames.has(fn) && !localNames.has(fn)) {
                            if (!isBoundInVm(fn)) {
                                if (!probeRequiredFns.includes(fn)) probeRequiredFns.push(fn);
                                if (!userDefNames.includes(fn) && !missingFns.includes(fn)) missingFns.push(fn);
                            }
                        }
                    }
                    // Reject bare literals / expression-only submissions when the hidden probe needs an unbound procedure!
                    if (probeRequiredFns.length > 0 && !hasDefines) {
                        errText += `This exercise requires defining a procedure (${probeRequiredFns.join(", ")}), not returning a hardcoded value.\n`
                            + `Hint: Write (define (${probeRequiredFns[0]} ...) ...) and press Check solution again.\n`;
                        status = 1;
                    } else if (hasDefines || probeRequiredFns.length > 0 || probeSrc) {
                        if (missingFns.length === 1 && userDefNames.length > 0) {
                            const probeFn = missingFns[0];
                            const studentProc = [...userDefNames].reverse().find((n) => isProcInVm(n));
                            if (studentProc) {
                                curOut.length = 0; curErr.length = 0;
                                try {
                                    vm.ccall("repl_eval", "string", ["string"], [`(define ${probeFn} ${studentProc})`]);
                                    if (decode(curErr).trim() === "") {
                                        allOuts.push(`;; Note: graded your procedure '${studentProc}' as '${probeFn}'`);
                                    }
                                } catch (_) {}
                            }
                        }
                        curOut.length = 0; curErr.length = 0;
                        const pret = vm.ccall("repl_eval", "string", ["string"], [probeSrc]) || "";
                        const po = (decode(curOut) || pret).replace(/\n+$/, "");
                        const pe = decode(curErr).trim();
                        if (pe) {
                            const expectHint = missingFns.length ? `\n(Expected procedure name in test: ${missingFns.join(", ")}.)` : "\n(Tip: click Show Hint to check the expected procedure name.)";
                            errText += "Your code ran cleanly, but the hidden verification probe failed:\n" + pe + expectHint + "\n";
                            status = 1;
                        } else if (po) {
                            const plines = po.split("\n");
                            observed = plines[plines.length - 1];
                        }
                    }
                }
                const combinedOut = (allOuts.length ? allOuts.join("\n") + "\n" : "")
                    + (status === 0 && observed !== "" ? "SICP observation\n" + observed + "\n" : "");
                self.postMessage({status, out: combinedOut, err: formatFriendlyError(errText, userSrc)});
                return;
            } else if (data.source && data.source.startsWith(";;__ESHKOL_ATTEMPT__\n")) {
                importScripts(data.vmScriptUrl || "/eshkol-vm.js");
                const rawAttempt = data.source.slice(";;__ESHKOL_ATTEMPT__\n".length);
                let beforeSrc = "", userSrc = rawAttempt;
                const uMark = "\n;;__USER__\n";
                const bMark = ";;__BEFORE__\n";
                if (rawAttempt.startsWith(bMark) && rawAttempt.includes(uMark)) {
                    const idx = rawAttempt.indexOf(uMark);
                    beforeSrc = rawAttempt.slice(bMark.length, idx);
                    userSrc = rawAttempt.slice(idx + uMark.length);
                }
                let curOut = [], curErr = [];
                const repIo = {
                    stdout: put(curOut), stderr: put(curErr),
                    print: s => new TextEncoder().encode(s + "\n").forEach(put(curOut)),
                    printErr: s => new TextEncoder().encode(s + "\n").forEach(put(curErr))
                };
                const vm = await EshkolVM(repIo);
                if (beforeSrc) {
                    for (const bf of splitTopLevelForms(beforeSrc)) {
                        curOut.length = 0; curErr.length = 0;
                        try { vm.ccall("repl_eval", "string", ["string"], [bf]); } catch (_) {}
                    }
                }
                const forms = splitTopLevelForms(userSrc);
                if (forms.length === 0) {
                    self.postMessage({
                        status: 1,
                        out: "",
                        err: "No Eshkol code to check yet — write your solution in the editor and click Check solution again."
                    });
                    return;
                }
                const isDefForm = f => /^\(\s*(define|define-syntax|define-record-type|require|import|set!|set-car!|set-cdr!)\b/.test(f);
                const allOuts = [];
                let lastVal = "";
                let errText = "";
                status = 0;
                for (const f of forms) {
                    curOut.length = 0;
                    curErr.length = 0;
                    const ret = vm.ccall("repl_eval", "string", ["string"], [f]) || "";
                    const oStr = (decode(curOut) || ret).replace(/\n+$/, "");
                    const eStr = decode(curErr).trim();
                    if (eStr) {
                        errText += eStr + "\n";
                        status = 1;
                        break;
                    }
                    if (oStr && !(isDefForm(f) && oStr === "()")) {
                        allOuts.push(oStr);
                        const lines = oStr.split("\n");
                        lastVal = lines[lines.length - 1];
                    }
                }
                const combinedOut = (allOuts.length ? allOuts.join("\n") + "\n" : "")
                    + (status === 0 && lastVal !== "" ? "SICP observation\n" + lastVal + "\n" : "");
                const friendlyErr = formatFriendlyError(errText, userSrc);
                self.postMessage({status, out: combinedOut, err: friendlyErr});
                return;
            } else {
                importScripts(data.vmScriptUrl || "/eshkol-vm.js");
                const vm = await EshkolVM(io);
                status = vm.ccall("run_program", "number", ["string"], [data.source]);
            }
        } catch (e) {
            if (e.name === "ExitStatus") status = e.status;
            else error = e.message || String(e);
        }
        const rawErr = decode(err) + error;
        self.postMessage({status, out: decode(out), err: formatFriendlyError(rawErr, data.source), elapsed_ms: Math.round(performance.now() - tStart)});
    };
}

function workerImports(rt) {
    const imports = rt.createImports();
    let worker, timer;
    function stop() {
        clearTimeout(timer);
        if (worker) worker.terminate();
        worker = null;
        return 0;
    }
    imports.env.web_vm_stop = stop;
    imports.env.web_vm_run = (ptr, tag, timeout, maxBytes, modulePtr) => {
        stop();
        const current = new Worker("/vm-worker.js");
        worker = current;
        const finish = ({status, out, err}) => {
            if (worker !== current) return;
            stop();
            const result = rt.createHandle({status, out, err, lines: out.split("\n")});
            rt.dispatchToWasm(3, tag, result, 0);
            rt.releaseHandle(result);
        };
        const fail = err => finish({status: -1, out: "", err});
        timer = setTimeout(() => fail("Execution timed out"), timeout);
        current.onerror = e => fail(e.message || "Worker failed to load");
        current.onmessage = e => finish(e.data);
        current.postMessage({source: rt.readString(ptr), maxBytes, module: rt.readString(modulePtr)});
        return 0;
    };
    return imports;
}
