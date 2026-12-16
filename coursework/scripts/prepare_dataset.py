"""Build the reproducible coursework subset from official DF24/DF20 files."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

SEED = 429
CLASSES = sorted((
    "Agaricus campestris", "Agaricus xanthodermus", "Amanita citrina",
    "Amanita muscaria", "Amanita pantherina", "Amanita phalloides",
    "Amanita rubescens", "Boletus edulis", "Mycena galericulata",
    "Russula cyanoxantha", "Russula ochroleuca", "Russula vesca",
))
UNKNOWN = {
    "ood_val": ("Amanita fulva", "Amanita excelsa", "Mycena pura"),
    "ood_test": ("Agaricus arvensis", "Russula nigricans", "Mycena rosea"),
}
FIELDS = ("path", "split", "taxon", "observation_id", "kind", "source",
          "source_url", "author", "license")
DF_SOURCE = "https://github.com/BohemianVRA/DanishFungiDataset#license"
METADATA_URL = "https://ptak.felk.cvut.cz/plants/DanishFungiDataset/DanishFungi2024-Mini.zip"
IMAGES_URL = "https://ptak.felk.cvut.cz/plants/DanishFungiDataset/DF20-300px.tar.gz"
SPLIT_PRIORITY = {"test": 0, "ood_test": 1, "val": 2, "ood_val": 3, "train": 4}


def metadata(path):
    groups = {}
    with zipfile.ZipFile(path) as archive:
        for part in ("train", "pubtest"):
            by_taxon = defaultdict(lambda: defaultdict(list))
            member = f"DanishFungi2024-Mini-{part}.csv"
            with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if (row["countryCode"] == "DK" and row["taxonRank"] == "SPECIES"
                            and re.fullmatch(r"[0-9]+-[0-9]+", row["ImageUniqueID"])
                            and row["ImageUniqueID"].startswith(row["observationID"] + "-")):
                        by_taxon[row["species"]][row["observationID"]].append(row)
            groups[part] = by_taxon
    return groups


def inventory(path):
    groups = metadata(path)
    train = {key for observations in groups["train"].values() for key in observations}
    test = {key for observations in groups["pubtest"].values() for key in observations}
    if train & test:
        raise ValueError(f"{len(train & test)} shared source observation IDs")
    result = {
        "metadata_url": METADATA_URL,
        "metadata_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "images_url": IMAGES_URL,
        "terms_url": DF_SOURCE,
        "seed": SEED,
        "country": "DK",
        "classes": {
            name: {
                part: {
                    "observations": len(groups[part][name]),
                    "photos": sum(map(len, groups[part][name].values())),
                }
                for part in groups
            }
            for name in CLASSES
        },
        "official_shared_observation_ids": 0,
    }
    for name, stats in result["classes"].items():
        if stats["train"]["observations"] < 65 or stats["pubtest"]["observations"] < 8:
            raise ValueError(f"Too few observations for {name}: {stats}")
    return result, groups


def shuffled(groups, taxon, rng):
    observations = groups[taxon]
    ids = sorted(observations)
    rng.shuffle(ids)
    return [rng.choice(sorted(observations[key], key=lambda row: row["ImageUniqueID"])) for key in ids]


def choose(groups, train_per_class):
    rng = random.Random(SEED)
    selected = {}

    def add(rows, split, kind):
        for row in rows:
            key = row["ImageUniqueID"]
            if key in selected:
                raise ValueError(f"Selected source image twice: {key}")
            selected[key] = {
                "path": f"images/df24/{key}.jpg",
                "split": split,
                "taxon": row["species"],
                "observation_id": "gbif:" + row["observationID"],
                "kind": kind,
                "source": "DF24-Mini metadata; DF20-300px images",
                "source_url": "https://www.gbif.org/occurrence/" + row["observationID"],
                "author": row["rightsHolder"],
                "license": "Noncommercial research only; DF20 terms",
            }

    for taxon in CLASSES:
        train = shuffled(groups["train"], taxon, rng)
        test = shuffled(groups["pubtest"], taxon, rng)
        n_val = min(24, max(14, len(train) // 5))
        add(train[:n_val], "val", "known_species")
        add(train[n_val:n_val + train_per_class], "train", "known_species")
        add(test[:24], "test", "known_species")
        add(test[24:27], "ood_test", "degraded")
        add(train[n_val + train_per_class:n_val + train_per_class + 3], "ood_val", "degraded")
    for split, taxa in UNKNOWN.items():
        part = "train" if split == "ood_val" else "pubtest"
        for taxon in taxa:
            add(shuffled(groups[part], taxon, rng)[:20], split, "unknown_fungus")
    return selected


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def extract(stream, root, selected):
    missing = set(selected)
    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024**2) as archive:
        for member in archive:
            image_path = PurePosixPath(member.name)
            key = image_path.stem
            if (not member.isfile() or image_path.suffix.lower() not in {".jpg", ".jpeg"}
                    or key not in missing or not 0 < member.size <= 2 * 1024**2):
                continue
            if len(image_path.parts) != 2 or image_path.parts[0] != "DF20_300":
                continue
            row = selected[key]
            data = archive.extractfile(member).read()
            target = root / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(data)) as original:
                pixels = ImageOps.exif_transpose(original).convert("RGB")
                if min(pixels.size) < 16:
                    continue
                if row["kind"] == "degraded":
                    pixels.thumbnail((15, 15), Image.Resampling.BOX)
                    pixels.resize((128, 128), Image.Resampling.BILINEAR).save(target, quality=82)
                else:
                    target.write_bytes(data)
            missing.remove(key)
            if len(missing) % 250 == 0:
                print(f"Extracted {len(selected) - len(missing)}/{len(selected)}", flush=True)
            if not missing:
                break
    return sorted(missing)


def digest(path):
    with Image.open(path) as image:
        pixels = ImageOps.exif_transpose(image).convert("RGB")
        prefix = f"{pixels.width}x{pixels.height}:".encode()
        return hashlib.sha256(prefix + pixels.tobytes()).hexdigest()


def prepare(args):
    passport, groups = inventory(args.metadata)
    selected = choose(groups, args.train_per_class)
    if args.archive == "-":
        missing = extract(sys.stdin.buffer, args.output, selected)
    else:
        with Path(args.archive).open("rb") as stream:
            missing = extract(stream, args.output, selected)
    rows = [row for key, row in selected.items() if key not in missing]
    if args.ood_csv:
        with args.ood_csv.open(encoding="utf-8") as file:
            rows.extend({**row, "kind": "not_fungus"} for row in csv.DictReader(file))

    unique = []
    duplicates = []
    by_digest = {}
    for row in sorted(rows, key=lambda row: (SPLIT_PRIORITY[row["split"]], row["path"])):
        signature = digest(args.output / row["path"])
        if signature in by_digest:
            duplicates.append({"kept": by_digest[signature], "removed": row["path"]})
            continue
        by_digest[signature] = row["path"]
        unique.append(row)

    write_csv(args.output / "manifest.csv", unique)
    write_json(args.output / "classes.json", CLASSES)
    passport.update({
        "max_train_observations_per_class": args.train_per_class,
        "missing_source_images": missing,
        "exact_pixel_duplicates_removed": duplicates,
        "unknown_fungi": UNKNOWN,
    })
    write_json(args.output / "passport.json", passport)
    check(args.output)


def check(root):
    root = root.resolve()
    with (root / "manifest.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    classes = json.loads((root / "classes.json").read_text())
    if classes != CLASSES:
        raise ValueError("Class list does not match the selected DF24-Mini subset")
    by_observation = {}
    by_digest = {}
    matrix = defaultdict(Counter)
    unknown_groups = defaultdict(Counter)
    for row in rows:
        path = (root / row["path"]).resolve()
        kind, split, taxon, observation = (row[k] for k in ("kind","split","taxon","observation_id"))
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid image: {path}")
        if observation in by_observation:
            raise ValueError(f"Repeated observation: {observation}")
        by_observation[observation] = split
        signature = digest(path)
        if signature in by_digest:
            raise ValueError(f"Identical image: {path} and {by_digest[signature]}")
        by_digest[signature] = str(path)
        if split in ("train", "val", "test"):
            if kind != "known_species" or taxon not in classes:
                raise ValueError(f"Invalid known row: {row}")
            matrix[taxon][split] += 1
        else:
            if split not in ("ood_val", "ood_test") or kind not in ("degraded", "unknown_fungus", "not_fungus"):
                raise ValueError(f"Invalid refusal row: {row}")
            if kind == "unknown_fungus" and taxon in classes:
                raise ValueError(f"Known taxon in novel-species set: {row}")
            unknown_groups[split][kind] += 1
    for name in classes:
        for split, minimum in (("train", 55), ("val", 12), ("test", 7)):
            if matrix[name][split] < minimum:
                raise ValueError(f"{name} has too few {split} images: {matrix[name][split]}")
    for split in ("ood_val", "ood_test"):
        for kind in ("degraded", "unknown_fungus", "not_fungus"):
            if unknown_groups[split][kind] < 6:
                raise ValueError(f"{split} missing diversity: {unknown_groups[split]}")
    report = {
        "images": len(rows),
        "splits": dict(Counter(row["split"] for row in rows)),
        "per_species": matrix,
        "ood": unknown_groups,
        "observation_overlap": 0,
        "identical_image_overlap": 0,
    }
    write_json(root / "checks.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_subparsers(dest="command", required=True)
    inspect = args.add_parser("inventory")
    inspect.add_argument("--metadata", required=True, type=Path)
    prepare_parser = args.add_parser("prepare")
    prepare_parser.add_argument("--metadata", required=True, type=Path)
    prepare_parser.add_argument("--archive", required=True, help="Local archive or - for stdin")
    prepare_parser.add_argument("--output", required=True, type=Path)
    prepare_parser.add_argument("--ood-csv", required=True, type=Path)
    prepare_parser.add_argument("--train-per-class", type=int, default=125)
    verify = args.add_parser("check")
    verify.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    if options.command == "inventory":
        print(json.dumps(inventory(options.metadata)[0], ensure_ascii=False, indent=2))
    elif options.command == "prepare":
        prepare(options)
    else:
        check(options.output)


if __name__ == "__main__":
    main()
