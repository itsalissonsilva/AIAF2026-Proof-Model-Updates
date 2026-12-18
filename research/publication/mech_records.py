"""Recover checksum-protected JSON from local or Hugging Face job output."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib


def recover(path):
    meta,done,fits,chunks = [],[],[],{}
    for line in path.read_text(encoding="utf8").splitlines():
        tag,_,rest = line.partition(" ")
        if tag in ("META","DONE","FIT"):
            {"META":meta,"DONE":done,"FIT":fits}[tag].append(json.loads(rest))
        if tag=="PACK":
            key,digest,offset,length,chunk = json.loads(rest)
            assert offset%9000==0
            parts = chunks.setdefault((key,digest,length),{})
            assert offset not in parts
            parts[offset] = chunk
    assert len(meta)==len(done)==1
    rows = {}
    for (key,digest,length),parts in chunks.items():
        encoded = "".join(parts[i] for i in sorted(parts))
        assert len(encoded)==length and key not in rows
        data = zlib.decompress(base64.b64decode(encoded,validate=True))
        assert hashlib.sha256(data).hexdigest()==digest
        rows[key] = json.loads(data)
    return dict(meta=meta[0],done=done[0],fits=fits,rows=rows)


def save(path,value):
    path.write_text(json.dumps(value,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")


if __name__=="__main__":
    for file in sys.argv[1:]:
        data = recover(Path(file))
        name = data["meta"]["mode"]
        save(Path("results")/(name+".json"),data)
        print(name,len(data["fits"]),data["done"])
