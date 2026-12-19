"""Fetch only the fixed R1 MIDI files and R3 official test MP3 members."""

import bz2
import concurrent.futures
import json
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FMA = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
MIDI = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"


def fetch_midi():
    folder = ROOT / "data/maestro"
    selected = json.loads((ROOT / "index/maestro_direct_render.json").read_text())
    archive = ROOT / "data/maestro-v3.0.0-midi.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        with requests.get(MIDI, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        with zipfile.ZipFile(tmp) as z:
            assert len(z.infolist()) > 1000
        tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        members = {name.split("/", 1)[-1]: name for name in z.namelist()}
        for row in selected:
            name = row["midi_filename"]
            data = z.read(members[name])
            dest = folder / name
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                assert dest.read_bytes() == data
            else:
                dest.write_bytes(data)
    print(f"Verified {len(selected)} fixed MIDI members", flush=True)


def fetch_fma():
    manifest = json.loads((ROOT / "index/fma_r3_holdout.json").read_text())
    dest = ROOT / "data/fma_r3_holdout"
    dest.mkdir(exist_ok=True)
    archive = ROOT / "data/controls_full/fma_small.zip"
    with zipfile.ZipFile(archive) as z:
        info = {
            int(Path(i.filename).stem): i
            for i in z.infolist()
            if i.filename.endswith(".mp3")
        }

    def fetch(row):
        uid = row["id"]
        member = info[uid]
        out = dest / f"{uid:06d}.mp3"
        if out.exists():
            data = out.read_bytes()
            if len(data) == member.file_size and zlib.crc32(data) == member.CRC:
                return
        # Read the member and local header in one HTTP range. Extra-field padding
        # is small in this archive; 65535 allows any valid ZIP local extra field.
        start = member.header_offset
        end = min(
            7679594874,
            start
            + 30
            + len(member.filename.encode())
            + 65535
            + member.compress_size
            - 1,
        )
        for attempt in range(5):
            try:
                resp = requests.get(
                    FMA,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    timeout=(20, 120),
                )
                if resp.status_code != 206 or not resp.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{end}/"):
                    raise OSError(
                        f"Unexpected HTTP {resp.status_code} {resp.headers.get('Content-Range')}"
                    )
                raw = resp.content
                if raw[:4] != b"PK\x03\x04":
                    raise OSError("Invalid member header")
                n, e = struct.unpack_from("<HH", raw, 26)
                offset = 30 + n + e
                payload = raw[offset : offset + member.compress_size]
                if member.compress_type == zipfile.ZIP_DEFLATED:
                    data = zlib.decompress(payload, -15)
                elif member.compress_type == zipfile.ZIP_BZIP2:
                    data = bz2.decompress(payload)
                elif member.compress_type == zipfile.ZIP_STORED:
                    data = payload
                else:
                    raise OSError(f"Unexpected compression {member.compress_type}")
                if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                    raise OSError("Member CRC/size mismatch")
                tmp = out.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(out)
                return
            except (requests.RequestException, OSError, zlib.error) as err:
                print(f"{uid}: retry {attempt + 1}: {err}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(fetch, row) for row in manifest]
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            job.result()
            if i % 25 == 0 or i == len(jobs):
                print(f"FMA verified {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    {"midi": fetch_midi, "fma": fetch_fma}[sys.argv[1]]()
