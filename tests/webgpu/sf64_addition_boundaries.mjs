// Known-answer vectors for cancellation and the subnormal-to-normal boundary.
export async function checkSf64Addition(backend, operations) {
    const count = 4096;
    const memory = new WebAssembly.Memory({ initial: 2 });
    const words = new BigUint64Array(memory.buffer);
    const numbers = new Float64Array(memory.buffer);
    const expected = new Float64Array(count);
    const expectedBits = new BigUint64Array(expected.buffer);
    const sign = 1n << 63n;
    const fraction = (1n << 52n) - 1n;
    let seed = 529n;
    const randomFraction = () => {
        seed = BigInt.asUintN(64, seed * 6364136223846793005n + 1442695040888963407n);
        return seed & fraction;
    };
    const result = {};
    for (const kind of ['mixed', 'cancellation', 'subnormal']) {
        for (let i = 0; i < count; i++) {
            const a = randomFraction();
            const b = randomFraction();
            const signed = i % 2 ? sign : 0n;
            if (kind === 'subnormal') {
                words[i] = a | signed;
                words[count + i] = b | signed;
            } else {
                const exponent = BigInt(560 + i % 900) << 52n;
                words[i] = (exponent + a) | signed;
                const magnitude = kind === 'mixed' ? exponent + b : exponent + a + BigInt(1 + i % 127);
                words[count + i] = magnitude | (signed ^ sign);
            }
            expected[i] = numbers[i] + numbers[count + i];
        }
        const receipt = await backend.elementwiseF64(0, count * 8, count * 16, count, operations.ADD, memory);
        if (receipt.path !== 'webgpu:elem_sf64') throw new Error('missing GPU sf64 dispatch for ' + kind);
        let mismatches = 0;
        for (let i = 0; i < count; i++) {
            if (words[2 * count + i] !== expectedBits[i]) mismatches++;
        }
        if (mismatches) throw new Error(kind + ': ' + mismatches + ' incorrect sf64 sums of ' + count);
        result[kind] = count;
    }
    return result;
}
