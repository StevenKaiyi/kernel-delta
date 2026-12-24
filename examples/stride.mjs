// Synthetic Kineto traces for the page and CLI tests. Only the presence of
// Input Strides changes between the two views. All timings are in µs.
export function stridePair({ includeStrides = true } = {}) {
  return [[10, 20], [15, 15]].map(times => {
    const traceEvents = [];
    for (const [i, stride] of [[64, 1], [1, 64]].entries()) {
      for (let j = 1; j <= 3; j++) {
        const id = 3 * i + j;
        const args = { 'External id': id, 'Input Dims': [[64, 64]], 'Input type': ['float'] };
        if (includeStrides) args['Input Strides'] = [stride];
        traceEvents.push(
          { cat: 'cpu_op', name: 'aten::cos', ph: 'X', args },
          { cat: 'kernel', ph: 'X', dur: times[i], args: { 'External id': id, device: 0 } },
        );
      }
    }
    return JSON.stringify({ deviceProperties: [{ id: 0, name: 'Synthetic' }], traceEvents });
  });
}
