"""Download and extract a labeled subset from the pinned UKIDSS release."""

import csv
import hashlib
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from src.model import LABELS

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "sample_manifest.csv"
IMAGE_DIR = ROOT / "data" / "images"
PREFIX = "smooth-or-featured-ukidss_"
SOURCE = (
    "https://huggingface.co/datasets/mwalmsley/gz_ukidss/resolve/"
    "d304276c025416f4e2c97ffc6aeab6c303b87567/data"
)
SHARDS = {
    "train-00000-of-00013.parquet": (486877691, "bc186dfd57828920a7d5142a6f66bac887e1d487a1bdc62745f3b223e8dbbead"),
    "train-00001-of-00013.parquet": (487438943, "0253ffa0e6f878fc1eafbedce3fbcb7f8aa938b84a8e70ec080c5bccd8d7de48"),
    "train-00002-of-00013.parquet": (487384625, "00dceaeca28410f5d4735c1317b49c82b33d3732cf807f8eb94ec85a10bc878f"),
    "train-00003-of-00013.parquet": (486775385, "a02c3e0dbf2b15ca815f998ecf91deb4310c303948a08a07cad63b53a092f89a"),
    "train-00004-of-00013.parquet": (485454606, "33b13c7d5ee62b157d55e4292d6869e32cdd8fd0dc116e6f293cc456adce79ad"),
    "train-00005-of-00013.parquet": (487650135, "1cc7b4d5a56f846ee46601d46aaeae9b483cbabbf73e7159335f6ba31a028c94"),
}
FIELDS = ("source_shard", "source_row", "galaxy_id", "label", "vote_fraction", "votes")
SAMPLE_SEED = 596
SAMPLE_PER_CLASS = 600
PER_SHARD_PER_CLASS = 150


def verify_digest(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def get_shard(name):
    path = ROOT / "data" / "source" / name
    size, sha256 = SHARDS[name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        print(f"Downloading {name}", flush=True)
        download_ranges(f"{SOURCE}/{name}", size, temp)
        verify_digest(temp, sha256)
        temp.replace(path)
    else:
        verify_digest(path, sha256)
    return pq.ParquetFile(path)


def download_ranges(url, size, target):
    # The CDN accepts byte ranges even when a full-file response stalls.
    chunk_size = 8 << 20
    ranges = [(start, min(start + chunk_size, size) - 1) for start in range(0, size, chunk_size)]

    def fetch(bounds):
        start, end = bounds
        with requests.Session() as client:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            client.mount("https://", HTTPAdapter(max_retries=retry))
            response = client.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 60))
            response.raise_for_status()
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                raise ValueError(f"Unexpected CDN range for bytes {start}-{end}")
            if len(response.content) != end - start + 1:
                raise ValueError(f"Incomplete CDN response for bytes {start}-{end}")
            return response.content

    with target.open("wb") as stream, ThreadPoolExecutor(max_workers=6) as pool:
        for first in range(0, len(ranges), 6):
            stream.writelines(pool.map(fetch, ranges[first:first + 6]))
            stream.flush()
            if first == 0 or first % 24 == 0:
                print(f"Downloaded {stream.tell() >> 20}/{size >> 20} MiB", flush=True)


def select_sample(sources):
    seen = set()
    samples = []
    rng = random.Random(SAMPLE_SEED)
    votes_key = PREFIX + "total-votes"
    score_keys = {label: PREFIX + label + "_fraction" for label in LABELS}
    for name in SHARDS:
        sources[name] = get_shard(name)
        rows = sources[name].read(columns=["id_str", votes_key, *score_keys.values()]).to_pylist()
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        candidates = {label: [] for label in LABELS}
        source_ids = set()
        for index in indices:
            row = rows[index]
            votes, galaxy_id = row[votes_key], row["id_str"]
            if votes < 10 or galaxy_id in seen or galaxy_id in source_ids:
                continue
            for label, key in score_keys.items():
                fraction = row[key]
                if fraction is not None and fraction >= 0.70:
                    candidates[label].append(dict(source_shard=name, source_row=index, galaxy_id=galaxy_id,
                                                  label=label, vote_fraction=fraction, votes=votes))
                    source_ids.add(galaxy_id)
        remaining = SAMPLE_PER_CLASS - len(samples) // len(LABELS)
        count = min(PER_SHARD_PER_CLASS, remaining, *map(len, candidates.values()))
        for group in candidates.values():
            samples.extend(group[:count])
            seen.update(sample["galaxy_id"] for sample in group[:count])
        print(f"Selected {count} per class from {name}; {len(samples)} total", flush=True)
        if len(samples) == SAMPLE_PER_CLASS * len(LABELS):
            break
    if len(samples) != SAMPLE_PER_CLASS * len(LABELS):
        raise RuntimeError(f"Insufficient high-consensus galaxies: {len(samples)}")
    return sorted(samples, key=lambda row: (row["source_shard"], row["source_row"]))


def read_manifest():
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def image_path(sample):
    shard = Path(sample["source_shard"]).stem
    return IMAGE_DIR / f"{shard}-{int(sample['source_row']):05d}.jpg"


def extract_images(source, samples):
    wanted = {int(sample["source_row"]): sample for sample in samples}
    offset = 0
    for batch in source.iter_batches(batch_size=128, columns=["id_str", "image"]):
        ids = batch.column("id_str")
        images = batch.column("image")
        for index in range(batch.num_rows):
            sample = wanted.pop(offset + index, None)
            if sample is None:
                continue
            if ids[index].as_py() != sample["galaxy_id"]:
                raise ValueError(f"Source row changed for {sample['galaxy_id']}")
            payload = images[index].as_py()["bytes"]
            with Image.open(io.BytesIO(payload)) as picture:
                picture.verify()
            destination = image_path(sample)
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
        if not wanted:
            return
        offset += batch.num_rows
    raise ValueError(f"Could not find {len(wanted)} images in the source shard")


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    sources = {}
    samples = read_manifest() if MANIFEST.exists() else select_sample(sources)
    for name in SHARDS:
        missing = [sample for sample in samples if sample["source_shard"] == name and not image_path(sample).exists()]
        if missing:
            source = sources[name] if name in sources else get_shard(name)
            extract_images(source, missing)
    if not all(image_path(sample).is_file() for sample in samples):
        raise ValueError("Some manifest images were not extracted")
    if not MANIFEST.exists():
        with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(samples)
    print(f"Image and label subset ready: {len(samples)} galaxies", flush=True)


if __name__ == "__main__":
    main()
