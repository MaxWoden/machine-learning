"""Verify that each trained class has a sourced species reference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"edible", "poisonous", "inedible", "conditional", "unknown"}


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Дублирующееся поле в каталоге: {key}")
        result[key] = value
    return result


def load_catalog(path):
    with path.open(encoding="utf-8") as file:
        catalog = json.load(file, object_pairs_hook=unique_fields)
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("Каталог должен быть непустым объектом JSON.")
    for taxon, entry in catalog.items():
        if not has_text(taxon) or taxon != " ".join(taxon.split()) or not isinstance(entry, dict):
            raise ValueError(f"Неверная запись о виде: {taxon!r}")
        if entry.get("scientificName") != taxon:
            raise ValueError(f"scientificName не совпадает с ключом: {taxon}")
        for field in ("name", "reference"):
            if not has_text(entry.get(field)):
                raise ValueError(f"Поле {field} пусто: {taxon}")
        status = entry.get("status")
        if not has_text(status) or status not in STATUSES:
            raise ValueError(f"Неизвестный справочный статус: {taxon}")
        source = entry.get("source")
        if not isinstance(source, dict) or not has_text(source.get("title")) or not has_text(source.get("url")):
            raise ValueError(f"Требуется источник с названием и ссылкой: {taxon}")
        url = urlsplit(source["url"])
        if url.scheme != "https" or not url.hostname or url.username is not None or any(
            character.isspace() for character in source["url"]
        ):
            raise ValueError(f"Ссылка на источник должна использовать HTTPS: {taxon}")
    return catalog


def known_taxa(manifest):
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        if not {"split", "taxon"} <= set(rows.fieldnames or ()):
            raise ValueError("В манифесте требуются колонки split и taxon.")
        taxa = {row["taxon"] for row in rows if row["split"] == "train"}
    if not taxa or not all(has_text(taxon) for taxon in taxa):
        raise ValueError("В обучающей выборке отсутствуют корректные названия видов.")
    return taxa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "data" / "species.json")
    parser.add_argument("--manifest", type=Path, help="Ограничить каталог классами split=train.")
    parser.add_argument("--output", type=Path, help="Сохранить новый JSON после проверок.")
    args = parser.parse_args()
    try:
        catalog = load_catalog(args.catalog)
        if args.manifest:
            taxa = known_taxa(args.manifest)
            missing = taxa - catalog.keys()
            if missing:
                raise ValueError("Не хватает справочных записей: " + ", ".join(sorted(missing)))
            catalog = {taxon: catalog[taxon] for taxon in sorted(taxa)}
        if args.output:
            if args.output.resolve() == args.catalog.resolve():
                raise ValueError("Укажите другой путь для результирующего каталога.")
            args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    counts = Counter(entry["status"] for entry in catalog.values())
    print(f"Проверено видов: {len(catalog)}. " + ", ".join(
        f"{status}={count}" for status, count in sorted(counts.items())
    ))


if __name__ == "__main__":
    main()
