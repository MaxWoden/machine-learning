"""Fetch one credited atlas photo per selected, labelled DF24-Mini observation."""
import argparse
import csv
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from prepare_dataset import (
    DF_SOURCE, SPLIT_PRIORITY, check, choose, digest, inventory, write_csv, write_json,
)

GBIF_ATLAS = "84d26682-f762-11e1-a439-00145eb45e9a"
GBIF_URL = "https://api.gbif.org/v1/occurrence/"
MEDIA_HOSTS = {"svampe.databasen.org"}


def read_url(url, limit):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "Myco-coursework/1.0"})
            with urlopen(request, timeout=9) as response:
                payload = response.read(limit + 1)
            if len(payload) > limit:
                raise ValueError(f"Oversize response: {url}")
            return payload
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("unreachable")


def photo(root, row):
    key = row["observation_id"].removeprefix("gbif:")
    row = {**row, "path": f"images/df24-atlas/{key}.jpg"}
    result_path = root / row["path"]
    cache = result_path.with_suffix(".json")
    if result_path.is_file() and cache.is_file():
        source = json.loads(cache.read_text())
        if source["kind"] == row["kind"] and source["taxon"] == row["taxon"]:
            return {**row, **{column: source[column] for column in ("source", "source_url", "author", "license")}}
    record = json.loads(read_url(GBIF_URL + key, 1024**2))
    if (str(record.get("key")) != key or record.get("datasetKey") != GBIF_ATLAS
            or record.get("species") != row["taxon"]):
        raise ValueError("GBIF taxon or dataset changed")
    for media in record.get("media", []):
        url = media.get("identifier", "")
        address = urlsplit(url)
        if address.scheme != "https" or address.hostname not in MEDIA_HOSTS or media.get("type") != "StillImage":
            continue
        try:
            raw = read_url(url, 20 * 1024**2)
            with Image.open(io.BytesIO(raw)) as image:
                pixels = ImageOps.exif_transpose(image).convert("RGB")
                if min(pixels.size) < 32:
                    continue
                pixels.thumbnail((300, 300), Image.Resampling.LANCZOS)
                if row["kind"] == "degraded":
                    pixels.thumbnail((15, 15), Image.Resampling.BOX)
                    pixels = pixels.resize((128, 128), Image.Resampling.BILINEAR)
                result_path.parent.mkdir(parents=True, exist_ok=True)
                pixels.save(result_path, "JPEG", quality=90)
            details = {**row,
                       "source": "DF24-Mini observation; Danish Fungal Atlas via GBIF",
                       "source_url": url,
                       "author": media.get("creator") or media.get("rightsHolder") or row["author"],
                       "license": (media.get("license") or "Original file under DF24 research-use terms; photo-specific licence not in GBIF record")}
            write_json(cache, details)
            return details
        except (OSError, ValueError):
            continue
    raise ValueError("No matching decodable atlas photo")


def collect(args):
    passport, groups = inventory(args.metadata)
    selected = list(choose(groups, args.train_per_class).values())
    random.Random(429).shuffle(selected)
    if args.probe:
        selected = selected[:args.probe]
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(photo, args.output, row): row for row in selected}
        for index, result in enumerate(as_completed(futures), 1):
            try:
                rows.append(result.result())
            except (OSError, ValueError, TimeoutError) as error:
                failures.append({"observation_id": futures[result]["observation_id"], "error": str(error)})
            if index % 100 == 0 or index == len(futures):
                print(f"{index}/{len(futures)} проверено, {len(rows)} снимков, {len(failures)} пропущено.", flush=True)
    if args.probe:
        print(json.dumps(failures, ensure_ascii=False))
        if not rows:
            raise RuntimeError("No probe photos downloaded")
        return

    with args.ood_csv.open(encoding="utf-8") as file:
        rows.extend({**row, "kind": "not_fungus"} for row in csv.DictReader(file))

    unique, duplicates, by_digest = [], [], {}
    for row in sorted(rows, key=lambda row: (SPLIT_PRIORITY[row["split"]], row["path"])):
        signature = digest(args.output / row["path"])
        if signature in by_digest:
            duplicates.append({"kept": by_digest[signature], "removed": row["path"]})
            continue
        by_digest[signature] = row["path"]
        unique.append(row)

    write_csv(args.output / "manifest.csv", unique)
    write_json(args.output / "classes.json", sorted(passport["classes"]))
    passport.update({
        "max_train_observations_per_class": args.train_per_class,
        "image_retrieval": "One image per labelled DF24-Mini observation using original media URLs from GBIF. The photo may differ from the benchmark crop.",
        "occurrence_source": "https://www.gbif.org/dataset/" + GBIF_ATLAS,
        "terms_url": DF_SOURCE,
        "missing_source_images": sorted(failures, key=lambda item: item["observation_id"]),
        "exact_pixel_duplicates_removed": duplicates,
    })
    write_json(args.output / "passport.json", passport)
    check(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ood-csv", required=True, type=Path)
    parser.add_argument("--train-per-class", default=84, type=int)
    parser.add_argument("--workers", default=12, type=int)
    parser.add_argument("--probe", type=int)
    collect(parser.parse_args())
