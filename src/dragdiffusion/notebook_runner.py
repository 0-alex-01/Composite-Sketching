"""Stream subprocess logs into a notebook, with elapsed time during silent phases."""
from queue import Queue, Empty
import subprocess
from threading import Thread


def run_command(command, cwd, label):
    from tqdm.auto import tqdm
    lines = Queue()
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        def read_output():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)
        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            with tqdm(desc=label, total=None, bar_format='{desc} | Laufzeit: {elapsed}') as timer:
                while True:
                    try:
                        line = lines.get(timeout=1)
                    except Empty:
                        timer.refresh()
                        continue
                    if line is None:
                        break
                    tqdm.write(line.rstrip())
                    timer.refresh()
            returncode = process.wait()
        finally:
            # Interrupting a cell must also stop the GPU child process.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join(timeout=2)
        if returncode:
            raise RuntimeError(f'{label} failed (exit {returncode}). See output above.')
