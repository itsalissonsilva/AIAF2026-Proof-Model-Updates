"""Reassemble checksummed GPU output without retaining the service logs."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib


def recover(path):
    chunks, fits, meta, done = {}, [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        kind, _, raw = line.partition(" ")
        if kind in ("META","FIT","DONE"):
            {"META":meta, "FIT":fits, "DONE":done}[kind].append(json.loads(raw))
        elif kind == "PACK":
            key, digest, offset, size, part = json.loads(raw)
            buf = chunks.setdefault((key,digest,size), {})
            assert offset not in buf and offset % 10000 == 0
            buf[offset] = part
    assert len(meta) == len(done) == 1
    rows = {}
    for (key,digest,size), buf in chunks.items():
        string = "".join(buf[k] for k in sorted(buf))
        assert len(string)==size and key not in rows
        payload = zlib.decompress(base64.b64decode(string,validate=True))
        assert hashlib.sha256(payload).hexdigest() == digest
        rows[key] = json.loads(payload)
    return dict(meta=meta[0], fits=fits, rows=rows, done=done[0])


def compact(file, row):
    Path(file).write_text(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n",encoding="utf-8")


if __name__ == "__main__":
    data = recover(sys.argv[1])
    compact(sys.argv[2],data)
    print(data["meta"]["mode"], data["done"])
    for key,row in data["rows"].items():
        if "3" in row:
            print(key, [list(map(sum,zip(*row[d]["positive"]))) for d in ("1","3")],
                  row["3"]["float_conflicts"],round(row["elapsed"],2))
