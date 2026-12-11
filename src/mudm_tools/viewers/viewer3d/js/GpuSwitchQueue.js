// Dataset switches for GpuMain: only the newest one ever finishes. The dataset dropdown fires on every change and the
// page does not block it while a dataset loads, so switches overlap, and their fetches can answer in any order.
//
// request(run) starts a switch; run({ step, exclusive, live }) does its work:
//   - step(promise) awaits a fetch and stops the switch right there when a newer one has started meanwhile;
//   - exclusive(fn) runs the store change: one at a time (it waits for the running one to settle) and only while this is
//     still the newest switch, so a superseded switch never interleaves with the next one on the store;
//   - live() tells whether this is still the newest switch.
// A stopped switch resolves { done: false } (also when it failed after being superseded): it never navigates, never shows
// its dataset and never reports its error. The newest switch resolves { done: true, value } or rejects with its own error.

const SUPERSEDED = Symbol('superseded');

export function createSwitchQueue() {
    let newest = 0;
    let running = Promise.resolve();   // the store change in progress; settled when there is none

    function request(run) {
        const id = ++newest;
        const live = () => id === newest;
        const stopIfStale = () => { if (!live()) throw SUPERSEDED; };
        const step = async (promise) => {
            const value = await promise;
            stopIfStale();
            return value;
        };
        const exclusive = (fn) => {
            const turn = running.then(() => { stopIfStale(); return fn(); });
            running = turn.then(() => {}, () => {});
            return turn.then((value) => { stopIfStale(); return value; });
        };
        return new Promise((resolve) => resolve(run({ step, exclusive, live }))).then(
            (value) => ({ done: true, value }),
            (err) => {
                if (err === SUPERSEDED || !live()) return { done: false };
                throw err;
            },
        );
    }

    return { request };
}
