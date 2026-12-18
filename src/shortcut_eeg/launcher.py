"""Runs a task list over worker processes, one per GPU, and restarts a worker that exits with an error."""
import os
import subprocess
import sys
import time


def n_workers(cfg, default_cpu=1):
    """Workers to start: the configured number, else one per GPU (default_cpu without a GPU)."""
    import torch
    if cfg.get('workers'):
        return int(cfg['workers'])
    return max(1, torch.cuda.device_count()) if torch.cuda.is_available() else default_cpu


def run_workers(module, cfg_file, tasks, path, nw, log_dir, log_name='worker{w}.log', quick=False, max_restarts=50,
                show=('subject acc', 'failed', 'error')):
    """Start `python -m <module> <cfg_file> <w> <nw>` for w = 0..nw-1 and wait until every task has a result.

    tasks: the task list (worker w takes tasks[w::nw]); path(task) -> file stem of its result (.npz, .failed).
    """
    import torch
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
    n_done0 = sum(os.path.exists(path(t) + '.npz') for t in tasks)
    print(len(tasks), 'runs |', n_done0, 'already done')

    def launch(w):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w) if torch.cuda.is_available() else '',
                   PYTHONPATH=os.path.abspath(src) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        log = open(os.path.join(log_dir, log_name.format(w=w)), 'a')
        return subprocess.Popen([sys.executable, '-m', module, cfg_file, str(w), str(nw)], env=env, stdout=log, stderr=subprocess.STDOUT)

    procs = {w: launch(w) for w in range(nw)}; restarts = {w: 0 for w in range(nw)}; shown = {w: 0 for w in range(nw)}
    t0 = time.time(); last = 0
    while procs:
        time.sleep(2 if quick else 30)
        for w, p in list(procs.items()):
            lines = open(os.path.join(log_dir, log_name.format(w=w))).read().splitlines()
            for line in lines[shown[w]:]:
                if any(s in line.lower() for s in show): print(line)
            shown[w] = len(lines)
            if p.poll() is not None:
                left = [t for t in tasks[w::nw] if not os.path.exists(path(t) + '.npz') and not os.path.exists(path(t) + '.failed')]
                if p.returncode != 0 and restarts[w] < max_restarts and left:
                    restarts[w] += 1; print(f'worker {w} exited ({p.returncode}), restart {restarts[w]}'); procs[w] = launch(w)
                else:
                    del procs[w]
        done = sum(os.path.exists(path(t) + '.npz') for t in tasks) - n_done0
        if done and time.time() - last > (5 if quick else 600):
            left = len(tasks) - n_done0 - done
            print(f'--- {done + n_done0}/{len(tasks)} done, {(time.time() - t0) / 60:.1f} min elapsed, '
                  f'projected remaining ~{(time.time() - t0) / done * left / 60:.0f} min'); last = time.time()
    n_ok = sum(os.path.exists(path(t) + '.npz') for t in tasks); n_fail = sum(os.path.exists(path(t) + '.failed') for t in tasks)
    print(f'finished: {n_ok} done, {n_fail} failed, {len(tasks) - n_ok - n_fail} not run')
