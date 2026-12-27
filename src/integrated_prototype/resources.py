"""Small memory preflight without importing a model framework."""
import os


def available_ram():
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        if os.name=='nt':
            import ctypes
            class Memory(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                          *[(name,ctypes.c_ulonglong) for name in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]]
            memory=Memory();memory.length=ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):return memory.available
        try:
            with open('/proc/meminfo') as stream:
                return next(int(line.split()[1])*1024 for line in stream if line.startswith('MemAvailable:'))
        except (OSError,StopIteration):return None


def require_ram(minimum,model):
    free=available_ram()
    if free is not None and free<minimum:
        raise ValueError(f'Für {model} sind nur {free/1e9:.2f} GB RAM frei; mindestens {minimum/1e9:.1f} GB erforderlich. '
                         'Andere Anwendungen schließen oder die vorbereitete Colab-Laufzeit verwenden.')
    return free
