"""Download open iNaturalist bird and plant photos for held-out OOD evaluation."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


API = "https://api.inaturalist.org/v1/observations"
BUCKET = "https://inaturalist-open-data.s3.amazonaws.com/photos"
LICENSES = {"cc0": "CC0", "cc-by": "CC BY"}
GROUPS = ("Aves", "Plantae")
SPLITS = ("ood_val", "ood_test")
FIELDS = ("path", "split", "taxon", "observation_id", "kind", "source", "source_url", "author", "license")
MAX_BYTES = 6 * 1024 * 1024


def fetch(url, limit):
    request = Request(url, headers={"User-Agent": "MycoCoursework/1.0 (small research sample)"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                body = response.read(limit + 1)
            if len(body) > limit:
                raise ValueError(f"Ответ превысил лимит: {url}")
            return body
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)


def photos(group, max_id):
    before = max_id + 1
    for _ in range(4):
        query = urlencode({
            "iconic_taxa": group, "quality_grade": "research", "rank": "species",
            "photos": "true", "photo_license": "cc0,cc-by", "order_by": "id",
            "order": "desc", "id_below": before, "per_page": 100,
        })
        observations = json.loads(fetch(f"{API}?{query}", 12 * 1024 * 1024))["results"]
        if not observations:
            return
        for observation in observations:
            taxon = observation.get("taxon") or {}
            name = taxon.get("name")
            observation_id = observation["id"]
            if (observation["quality_grade"] != "research" or taxon.get("iconic_taxon_name") != group
                    or taxon.get("rank") != "species" or not name or not 0 < observation_id <= max_id):
                continue
            for photo in observation["photos"]:
                path = urlsplit(photo.get("url") or "").path
                photo_id = photo.get("id")
                match = re.fullmatch(rf"/photos/{photo_id}/square\.(jpe?g|png)", path, flags=re.IGNORECASE)
                license_name = LICENSES.get(photo.get("license_code"))
                attribution = photo.get("attribution") or ""
                author = re.sub(r"^\(c\)\s*", "", attribution, flags=re.IGNORECASE)
                author = re.split(r"(?:,\s*|^)(?:some|no) rights reserved", author,
                                  maxsplit=1, flags=re.IGNORECASE)[0].strip()
                if license_name == "CC0" and not author:
                    observer = observation.get("user") or {}
                    author = (observer.get("name") or observer.get("login") or "").strip()
                if license_name and match and author and not photo.get("hidden") and isinstance(photo_id, int):
                    yield {
                        "taxon": name, "observation_id": observation_id, "author": author,
                        "license": license_name, "photo_id": photo_id, "extension": match[1].lower(),
                    }
                    break
        before = min(observation["id"] for observation in observations)
        time.sleep(1)


def download(candidate):
    source = f"{BUCKET}/{candidate['photo_id']}/medium.{candidate['extension']}"
    try:
        body = fetch(source, MAX_BYTES)
        with Image.open(io.BytesIO(body), formats=("JPEG", "PNG")) as original:
            if min(original.size) < 120 or max(original.size) > 1024:
                raise ValueError("Размер фотографии не соответствует версии medium.")
            image = ImageOps.exif_transpose(original).convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=91)
        return candidate, buffer.getvalue()
    except (OSError, ValueError) as error:
        print(f"Пропущено наблюдение {candidate['observation_id']}: {error}", file=sys.stderr)
        return candidate, None


def acquire_group(group, count, max_id, hashes, used_taxa, used_observations):
    selected = []
    candidates = photos(group, max_id)
    with ThreadPoolExecutor(max_workers=4) as pool:
        while len(selected) < count:
            batch = {}
            for candidate in candidates:
                taxon = candidate["taxon"]
                if (taxon in used_taxa or taxon in batch or candidate["observation_id"] in used_observations):
                    continue
                batch[taxon] = candidate
                if len(batch) >= min(10, count - len(selected)):
                    break
            if not batch:
                raise ValueError(f"{group}: получено {len(selected)} из {count} независимых наблюдений.")
            for candidate, data in pool.map(download, batch.values()):
                if not data:
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if digest in hashes:
                    continue
                hashes.add(digest)
                used_taxa.add(candidate["taxon"])
                used_observations.add(candidate["observation_id"])
                selected.append((candidate, data))
    return selected


def write_sample(data_root, manifest, selected):
    directory = data_root / "images" / "ood-other"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, candidate, data in selected:
        observation_id = candidate["observation_id"]
        file = directory / f"{observation_id}.jpg"
        file.write_bytes(data)
        rows.append({
            "path": file.relative_to(data_root).as_posix(), "split": split, "taxon": candidate["taxon"],
            "observation_id": observation_id, "kind": "non_mushroom", "source": "iNaturalist",
            "source_url": f"https://www.inaturalist.org/photos/{candidate['photo_id']}",
            "author": candidate["author"], "license": candidate["license"],
        })
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def verify(data_root, manifest, per_group):
    with manifest.open(newline="", encoding="utf-8") as file:
        table = csv.DictReader(file)
        if table.fieldnames != list(FIELDS):
            raise ValueError("Неожиданные колонки CSV.")
        rows = list(table)
    ids, taxa, hashes = set(), set(), set()
    counts = Counter()
    for row in rows:
        identifier = row["observation_id"]
        relative = f"images/ood-other/{identifier}.jpg"
        if not identifier.isdecimal() or row["path"] != relative or identifier in ids or row["taxon"] in taxa:
            raise ValueError(f"Дублирующееся наблюдение, вид или неверный путь: {identifier}")
        if (row["kind"] != "non_mushroom" or row["source"] != "iNaturalist"
                or not row["taxon"].strip() or not row["author"].strip() or row["license"] not in LICENSES.values()
                or not re.fullmatch(r"https://www\.inaturalist\.org/photos/[1-9][0-9]*", row["source_url"])):
            raise ValueError(f"Неполная атрибуция: {identifier}")
        file = data_root / relative
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Дубликат изображения: {identifier}")
        with Image.open(file, formats=("JPEG",)) as image:
            image.verify()
        ids.add(identifier)
        taxa.add(row["taxon"])
        hashes.add(digest)
        counts[row["split"]] += 1
    expected = per_group * len(GROUPS) // len(SPLITS)
    if counts != {split: expected for split in SPLITS}:
        raise ValueError(f"Ожидалось по {expected} фотографий в каждом сплите: {dict(counts)}.")
    print(f"Проверено {len(ids)} независимых наблюдений ({dict(counts)}). Манифест: {manifest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-group", type=int, default=30)
    parser.add_argument("--max-id", type=int, default=419357193)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.per_group <= 0 or args.per_group % 2:
        parser.error("--per-group должно быть положительным чётным числом.")
    manifest = args.output or args.data_root / "ood-other.csv"
    try:
        if not args.check:
            if manifest.exists():
                raise ValueError(f"Манифест уже существует. Проверьте его с --check: {manifest}")
            hashes, taxa, observations = set(), set(), set()
            randomizer = random.Random(args.seed)
            chosen = []
            for group in GROUPS:
                sample = acquire_group(group, args.per_group, args.max_id, hashes, taxa, observations)
                randomizer.shuffle(sample)
                half = len(sample) // 2
                for split, partition in zip(SPLITS, (sample[:half], sample[half:])):
                    chosen.extend((split, candidate, data) for candidate, data in partition)
                print(f"{group}: скачано {len(sample)} фотографий.", flush=True)
            write_sample(args.data_root, manifest, chosen)
        verify(args.data_root, manifest, args.per_group)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
