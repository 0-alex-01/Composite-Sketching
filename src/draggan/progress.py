"""Structured progress events for both terminal and notebook execution."""
import json
from queue import Queue, Empty
import subprocess
from threading import Thread

PREFIX = '@@DRAGGAN_PROGRESS@@'


def report(stage, step, total, **details):
    print(PREFIX + json.dumps(dict(stage=stage, step=step, total=total, **details)), flush=True)


def run_command(command, cwd, label):
    from tqdm.auto import tqdm
    lines = Queue()
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        def read():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)
        reader = Thread(target=read, daemon=True); reader.start()
        bar = tqdm(total=None, desc=label, unit='step')
        current_stage = None
        try:
            while True:
                try:
                    line = lines.get(timeout=1)
                except Empty:
                    bar.refresh(); continue
                if line is None:
                    break
                if line.startswith(PREFIX):
                    event = json.loads(line[len(PREFIX):])
                    if current_stage != event['stage']:
                        bar.close()
                        current_stage = event['stage']
                        unit = event.get('unit', 'step')
                        bar = tqdm(total=event['total'], initial=event['step'], desc=current_stage,
                                   unit=unit, unit_scale=unit == 'B')
                    bar.update(event['step'] - bar.n)
                    bar.set_postfix({k: v for k, v in event.items() if k not in ['stage', 'step', 'total', 'unit']})
                    bar.refresh()
                else:
                    tqdm.write(line.rstrip())
            code = process.wait()
        finally:
            bar.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
            reader.join(timeout=2)
        if code:
            raise RuntimeError(f'{label}: Exit {code}; siehe Ausgabe oben.')
