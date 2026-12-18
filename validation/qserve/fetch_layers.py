"""Fetch the ZIP index and layer-0 attention storages from an immutable PyTorch checkpoint."""
import argparse
import hashlib
import json
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

REV = "ade8a3884742fb31bcb76fd98cd4ed589aa58a70"
BASE = f"https://huggingface.co/mit-han-lab/Llama-3-8B-QServe-g128/resolve/{REV}"
SIZE = 5703679772
FIELDS = ("qweight", "s1_scales", "s2_zeros", "s2_scales")


def fetch(start, size):
    for attempt in range(4):
        try:
            end = start + size - 1
            r = requests.get(f"{BASE}/pytorch_model.bin?r={start}-{end}-{attempt}",
                             headers={"Range": f"bytes={start}-{end}"}, timeout=45)
            r.raise_for_status()
            assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {start}-{end}/{SIZE}"
            assert len(r.content) == size
            return r.content
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    config = requests.get(f"{BASE}/config.json", timeout=30)
    config.raise_for_status()
    (out / "config.json").write_bytes(config.content)
    sparse = out / "index.sparse"
    with sparse.open("wb") as f:
        f.truncate(SIZE)
        for pos in (0, SIZE - 1048576):
            f.seek(pos)
            f.write(fetch(pos, 1048576))
    with FakeTensorMode():
        shapes = torch.load(sparse, mmap=True, weights_only=True, map_location="cpu")
    with zipfile.ZipFile(sparse) as archive:
        entries = {(x.CRC,x.file_size,x.header_offset):x.filename for x in archive.infolist()}
    jobs = []
    for proj in ("self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.down_proj"):
        for field in FIELDS:
            key = "model.layers.0." + proj + "." + field
            t = shapes[key]
            assert t.storage_offset() == 0 and t.is_contiguous()
            offset = t.untyped_storage()._checkpoint_offset
            jobs.append((key, offset, t.numel() * t.element_size(), t))
    import zlib
    def get(job):
        key, offset, length, t = job
        # Sparse local headers outside the index read as zeros. Locate the
        # central-directory entry, then parse its real ZIP local header.
        matches = [(c,h,v) for (c,s,h),v in entries.items() if s == length and 0 < offset-h < 256]
        assert len(matches) == 1
        expected_crc, header, name = matches[0]
        payload = fetch(header, length + 256)
        assert payload[:4] == b"PK\x03\x04"
        namesize, extra = struct.unpack_from("<HH", payload, 26)
        assert payload[30:30+namesize].decode() == name
        skip = 30 + namesize + extra
        offset = header + skip
        data = payload[skip:skip+length]
        assert len(data) == length
        crc = zlib.crc32(data)
        assert crc == expected_crc
        matches = [v for (c,s,h),v in entries.items() if c == crc and s == length and 0 < offset-h < 256]
        assert len(matches) == 1
        return (key, torch.frombuffer(bytearray(data), dtype=t.dtype).reshape(t.shape),
                dict(key=key, entry=matches[0], offset=offset, bytes=length, shape=list(t.shape),
                     stride=list(t.stride()), dtype=str(t.dtype), sha256=hashlib.sha256(data).hexdigest()))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(get, jobs))
    torch.save({k:t for k,t,_ in results}, out / "layer.pt")
    (out / "manifest.json").write_text(json.dumps([row for _,_,row in results],indent=2))
    sparse.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
