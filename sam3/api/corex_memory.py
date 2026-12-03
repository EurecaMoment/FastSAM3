"""Real process memory from CoreX 1.2's NVML-compatible IXML interface.

The SDK's nvml.h declares the legacy pid/usedGpuMemory record. Bind that
exact ABI rather than passing modern pynvml v2/v3 records to this library.
"""
import ctypes
import os
from types import SimpleNamespace


class _ProcessInfo(ctypes.Structure):
    _fields_ = [('pid', ctypes.c_uint), ('usedGpuMemory', ctypes.c_ulonglong)]


class CorexProcessMemory:
    def __init__(self, visible_device=None):
        path = os.getenv('COREX_IXML_LIBRARY', '/usr/local/corex/lib64/libixml.so')
        self.lib = ctypes.CDLL(path)
        init = self.lib.nvmlInit_v2
        init.argtypes = []
        init.restype = ctypes.c_int
        self._check(init(), 'initialize IXML')
        visible = str(visible_device if visible_device is not None else
                      os.getenv('CUDA_VISIBLE_DEVICES', '0').split(',')[0]).strip()
        self.handle = ctypes.c_void_p()
        if visible.isdecimal():
            get = self.lib.nvmlDeviceGetHandleByIndex_v2
            get.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            get.restype = ctypes.c_int
            self._check(get(int(visible), ctypes.byref(self.handle)), 'select IXML device')
        else:
            get = self.lib.nvmlDeviceGetHandleByUUID
            get.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get.restype = ctypes.c_int
            self._check(get(visible.encode(), ctypes.byref(self.handle)), 'select IXML UUID')
        self.query = self.lib.nvmlDeviceGetComputeRunningProcesses
        self.query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                               ctypes.POINTER(_ProcessInfo)]
        self.query.restype = ctypes.c_int

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(f'CoreX could not {operation}: IXML status {code}')

    def processes(self):
        capacity = 32
        for _ in range(4):
            count = ctypes.c_uint(capacity)
            rows = (_ProcessInfo * capacity)()
            status = self.query(self.handle, ctypes.byref(count), rows)
            if status == 7:  # NVML_ERROR_INSUFFICIENT_SIZE, as declared by the SDK.
                capacity = max(capacity * 2, count.value + 8)
                continue
            self._check(status, 'sample process memory')
            return [SimpleNamespace(pid=int(rows[i].pid),
                                    usedGpuMemory=int(rows[i].usedGpuMemory))
                    for i in range(count.value)]
        raise RuntimeError('CoreX process list changed repeatedly during sampling')

    def used_bytes(self, pid=None):
        selected = os.getpid() if pid is None else int(pid)
        return sum(p.usedGpuMemory for p in self.processes() if p.pid == selected)
