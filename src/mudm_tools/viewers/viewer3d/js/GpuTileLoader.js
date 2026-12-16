// Main-thread owner of a small pool of tile workers: load(url) -> Promise<tile payload>.
// Workers are created lazily. Every job goes to a worker at once (the caller caps concurrency).
import { withVersion } from './GpuBootRules.js';

/** clamp((hardwareConcurrency || 2) - 1, 1, 4) */
export function defaultPoolSize(hardwareConcurrency) {
    return Math.min(4, Math.max(1, (hardwareConcurrency || 2) - 1));
}

function loadError(message, reason, status) {
    const e = new Error(message);
    e.reason = reason;
    e.status = status;
    return e;
}

export class GpuTileLoader {
    constructor({ versionSuffix = '', size = defaultPoolSize(navigator.hardwareConcurrency), WorkerCtor = Worker } = {}) {
        this._suffix = versionSuffix;
        this._size = size;
        this._WorkerCtor = WorkerCtor;
        this._workers = [];      // { worker, jobs: Map(id -> { resolve, reject }) } in creation order
        this._nextId = 1;
        this._disposed = false;
    }

    _createWorker() {
        const worker = new this._WorkerCtor(new URL(withVersion('./GpuTileWorker.js', this._suffix), import.meta.url), { type: 'module' });
        const slot = { worker, jobs: new Map(), answered: false };
        worker.onmessage = ev => { slot.answered = true; this._onReply(slot, ev.data); };
        worker.onerror = ev => this._onCrash(slot, ev);
        this._workers.push(slot);
        return slot;
    }

    _pick() {
        let best = null;
        for (const s of this._workers) if (!best || s.jobs.size < best.jobs.size) best = s;
        if (best && (best.jobs.size > 0 && this._workers.length < this._size)) return this._createWorker();
        return best || this._createWorker();
    }

    _onReply(slot, msg) {
        const job = msg && slot.jobs.get(msg.id);
        if (!job) return;
        slot.jobs.delete(msg.id);
        if (msg.ok) job.resolve(msg.tile);
        else job.reject(loadError(msg.error, msg.reason, msg.status));
    }

    // A worker that never answered and gets an error without a message could not start: the browser fires a plain
    // `error` Event when it cannot fetch or parse the worker's script (a script error at run time is an ErrorEvent with
    // its message). Its jobs fail with reason 'worker', which sends the page to the old viewer; any other crash fails
    // the worker's jobs with 'other' (the next job gets a new worker).
    _onCrash(slot, ev) {
        const i = this._workers.indexOf(slot);
        if (i >= 0) this._workers.splice(i, 1);
        try { slot.worker.terminate(); } catch (_) { /* already gone */ }
        const startup = !slot.answered && !(ev && ev.message);
        const why = (ev && ev.message) || (startup ? 'tile worker could not start' : 'tile worker failed');
        const jobs = [...slot.jobs.values()];
        slot.jobs.clear();
        for (const job of jobs) job.reject(loadError(why, startup ? 'worker' : 'other'));
    }

    load(url, { origin, smooth } = {}) {
        if (this._disposed) return Promise.reject(loadError('tile loader disposed', 'other'));
        return new Promise((resolve, reject) => {
            const slot = this._pick();
            const id = this._nextId++;
            slot.jobs.set(id, { resolve, reject });
            slot.worker.postMessage({ id, url, origin, smooth });
        });
    }

    dispose() {
        this._disposed = true;
        const slots = this._workers;
        this._workers = [];
        for (const slot of slots) {
            try { slot.worker.terminate(); } catch (_) { /* already gone */ }
            const jobs = [...slot.jobs.values()];
            slot.jobs.clear();
            for (const job of jobs) job.reject(loadError('tile loader disposed', 'other'));
        }
    }
}
