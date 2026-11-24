"""TP(.tp) 参考读取器：格式与 llama.cpp 侧必须逐字节一致。"""
import struct
import numpy as np
from pathlib import Path

MAGIC = b"TP01"

def fnv1a64(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h

def key_of(name: str, pos: int) -> int:
    return ((fnv1a64(name) * 1000003) + pos) & 0xFFFFFFFFFFFFFFFF

class TPFile:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(self.path, "rb")
        head = self.f.read(36)
        magic, ver, n_rows, d_model, dtype, layer, n_index = struct.unpack("<4sIQIIiQ", head)
        assert magic == MAGIC, magic
        assert ver == 1
        self.n_rows, self.d_model, self.dtype, self.layer = n_rows, d_model, dtype, layer
        self.index_off = self.f.tell()
        self.rows_off = self.index_off + n_index * 12
        idx = np.frombuffer(self.f.read(n_index * 12), dtype=np.dtype([("k", "<u8"), ("r", "<u4")]))
        self.keys = idx["k"]
        self.rids = idx["r"]
        self.n_index = n_index
        self.rows = np.memmap(self.path, dtype="<f2", mode="r", offset=self.rows_off,
                              shape=(n_rows, d_model))

    def lookup(self, name, pos):
        k = key_of(name, pos)
        i = int(np.searchsorted(self.keys, k))
        if i < self.n_index and self.keys[i] == k:
            return self.rows[int(self.rids[i])].astype(np.float32)
        return None

if __name__ == "__main__":
    import sys
    tp = TPFile(sys.argv[1] if len(sys.argv) > 1 else "/home/antionair/pkm_experiment/data/commands.tp")
    print(f"n_rows={tp.n_rows} d_model={tp.d_model} index={tp.n_index} layer={tp.layer}")
    for name, pos in [("Get-ChildItem", 0), ("robocopy", 0), ("json.dumps", 0), ("nope", 0)]:
        r = tp.lookup(name, pos)
        print(f"  {name}[{pos}] -> {'row ' + str(r.shape) + ' |r|=' + str(round(float(np.linalg.norm(r)),3)) if r is not None else 'MISS'}")
