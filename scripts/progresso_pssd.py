"""Progress and heartbeat utility for future PSSD runs; ETA is heuristic."""
from __future__ import annotations
import datetime as dt
import json
import threading
import time
from pathlib import Path

class Progress:
    def __init__(self, stage: str, total: int, log: str | Path, interval: float = 30):
        if total < 1 or interval <= 0:
            raise ValueError('total and interval must be positive')
        self.stage, self.total, self.log = stage, total, Path(log)
        self.interval = interval
        self.done = 0
        self.start = time.monotonic()
        self.unit_start = self.start
        self.label = None
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.thread = None
        self.last_duration = None
        self.terminal = False
        self.log.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        self._emit('start')
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self._emit('heartbeat')

    @staticmethod
    def _fmt(seconds):
        n = max(0, int(seconds))
        return f'{n//3600:02d}:{n%3600//60:02d}:{n%60:02d}'

    def _emit(self, kind, *, detail=None):
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.start
            remaining = max(self.total - self.done, 0)
            # Average elapsed time per completed unit, including setup overhead.
            estimate = (elapsed / self.done * remaining) if self.done and remaining else None
            eta = (dt.datetime.now().astimezone() + dt.timedelta(seconds=estimate)).isoformat(timespec='seconds') if estimate is not None else None
            record = {'time':dt.datetime.now().astimezone().isoformat(timespec='seconds'),
                'event':kind, 'stage':self.stage, 'completed':self.done, 'total':self.total,
                'elapsed_seconds':round(elapsed, 3), 'current':self.label,
                'current_elapsed_seconds':round(now-self.unit_start, 3) if self.label is not None else None,
                'last_unit_seconds':round(self.last_duration, 3) if self.last_duration is not None else None,
                'estimated_remaining_seconds':round(estimate, 3) if estimate is not None else None,
                'estimated_finish':eta, 'eta_note':'heurística; etapas podem ter durações diferentes' if estimate is not None else None,
                'detail':detail}
            with self.log.open('a',encoding='utf-8') as f:
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
            text=f"[{record['time']}] {self.stage} | {self.done}/{self.total} ({100*self.done/self.total:.1f}%) | decorrido {self._fmt(elapsed)}"
            if self.label is not None:text+=f" | atual {self.label}: {self._fmt(now-self.unit_start)}"
            if self.last_duration is not None:text+=f" | última unidade {self._fmt(self.last_duration)}"
            if estimate is not None:text+=f" | restante estimado {self._fmt(estimate)} | término estimado {eta} (provisório)"
            if detail:text+=f' | {detail}'
            print(text,flush=True)

    def begin(self, label):
        with self.lock:
            if self.terminal or self.label is not None or self.done >= self.total:
                raise RuntimeError('invalid progress transition')
            self.label=str(label);self.unit_start=time.monotonic();self._emit('unit_start')

    def finish(self):
        with self.lock:
            if self.terminal or self.label is None:raise RuntimeError('no active unit')
            self.last_duration=time.monotonic()-self.unit_start
            self.done+=1;self.label=None;self._emit('unit_complete')

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        if self.thread:self.thread.join(timeout=self.interval+1)
        with self.lock:
            if exc is not None:self._emit('error',detail=f'{exc_type.__name__}: {exc}')
            elif self.done != self.total:self._emit('incomplete',detail='etapa terminou antes de concluir todas as unidades')
            else:self._emit('complete')
            self.terminal=True
        return False
