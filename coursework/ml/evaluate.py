"""Evaluate and export the model chosen by validation data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from .common import Photos, classification_scores, inference_transform, load_manifest, write_json
from .train import cache_features, classifier, device_for


VARIANTS = ("frozen_head", "finetuned")


def model_from(checkpoint, device):
    network = resnet18(weights=None)
    network.fc = nn.Linear(network.fc.in_features, len(checkpoint["classes"]))
    network.load_state_dict(checkpoint["state_dict"])
    return network.to(device).eval()


def temperature_for(logits, labels):
    choices = torch.logspace(torch.log10(torch.tensor(0.25)), torch.log10(torch.tensor(5.0)), 61)
    choices = sorted({1.0, *choices.tolist()})
    return min(choices, key=lambda temperature: F.cross_entropy(logits / temperature, labels).item())


def at_threshold(known_confidence, correct, unknown_confidence, threshold):
    recognized = known_confidence >= threshold
    unknown_identified = unknown_confidence >= threshold
    recognized_count = int(recognized.sum())
    correct_count = int((recognized & correct).sum())
    accepted_unknown = int(unknown_identified.sum())
    known_rate = correct_count / len(known_confidence)
    unknown_rate = accepted_unknown / len(unknown_confidence)
    return {
        "known_total": len(known_confidence),
        "known_accepted": recognized_count,
        "known_correct_accepted": correct_count,
        "known_coverage": recognized_count / len(known_confidence),
        "known_accuracy_when_accepted": correct_count / recognized_count if recognized_count else None,
        "unknown_total": len(unknown_confidence),
        "unknown_false_accepts": accepted_unknown,
        "unknown_false_acceptance_rate": unknown_rate,
        "balanced_objective": (known_rate + 1 - unknown_rate) / 2,
    }


def select_threshold(known_confidence, correct, unknown_confidence):
    # With a >= decision rule, the set of accepted images changes only at an
    # observed score. Only known and unknown validation scores enter here.
    unique = torch.cat((known_confidence, unknown_confidence)).unique().sort().values.tolist()
    candidates = [0.0, *unique, 1.0]
    best = None
    for threshold in candidates:
        stats = at_threshold(known_confidence, correct, unknown_confidence, threshold)
        score = (
            stats["balanced_objective"], -stats["unknown_false_acceptance_rate"],
            stats["known_accuracy_when_accepted"] or 0, stats["known_coverage"],
        )
        if best is None or score > best[0]:
            best = (score, threshold, stats)
    return best[1], best[2]


def probabilities(logits, temperature):
    confidence, predicted = (logits / temperature).softmax(dim=-1).max(dim=-1)
    return confidence, predicted


def logits_for(head, dataset, batch_size, device):
    with torch.inference_mode():
        return torch.cat([
            head(features.to(device)).cpu()
            for features, _ in DataLoader(dataset, batch_size=batch_size)
        ])


def shared_prefix(networks):
    prefixes = [nn.Sequential(*list(network.children())[:-3]) for network in networks.values()]
    first, second = [prefix.state_dict() for prefix in prefixes]
    if first.keys() != second.keys() or not all(torch.equal(first[key].cpu(), second[key].cpu()) for key in first):
        raise ValueError("Зафиксированные слои двух моделей отличаются.")
    return prefixes[0]


def validate(checkpoint, datasets, network, args, device):
    head = nn.Sequential(network.layer4, classifier(network))
    known, unknown = [
        logits_for(head, datasets[split], args.batch_size, device)
        for split in ("val", "ood_val")
    ]
    labels = datasets["val"].tensors[1]
    temperature = temperature_for(known, labels)
    known_confidence, known_labels = probabilities(known, temperature)
    unknown_confidence, _ = probabilities(unknown, temperature)
    threshold, selective = select_threshold(known_confidence, known_labels == labels, unknown_confidence)
    return {
        "temperature": temperature, "threshold": threshold, "selection": selective,
        **classification_scores(known, labels, len(checkpoint["classes"]))[0],
    }


def reference_audit(rows, catalog):
    if not catalog:
        return None
    poisonous = [
        row for row in rows
        if row["split"] == "test" and catalog.get(row["taxon"], {}).get("status") == "poisonous"
    ]
    mistakes = [
        row for row in poisonous if catalog.get(row["predicted_taxon"], {}).get("status") == "edible"
    ]
    return {
        "poisonous_test_images": len(poisonous),
        "poisonous_predicted_as_edible": len(mistakes),
        "poisonous_accepted_as_edible": sum(row["accepted"] for row in mistakes),
        "example_paths": [row["path"] for row in sorted(mistakes, key=lambda item: -item["confidence"])[:5]],
    }


def test(checkpoint, datasets, network, validation, records, catalog, args, device):
    head = nn.Sequential(network.layer4, classifier(network))
    classes = checkpoint["classes"]
    rows = []
    pred = {}
    for split in ("test", "ood_test"):
        logits = logits_for(head, datasets[split], args.batch_size, device)
        confidence, predicted = probabilities(logits, validation["temperature"])
        pred[split] = logits, confidence, predicted
        for record, score, label in zip(records[split], confidence.tolist(), predicted.tolist()):
            candidate = classes[label]
            rows.append({
                "split": split, "path": record.path, "observation_id": record.observation_id,
                "kind": record.kind, "taxon": record.taxon, "predicted_taxon": candidate, "confidence": score,
                "accepted": score >= validation["threshold"], "correct": record.taxon == candidate,
            })
    labels = datasets["test"].tensors[1]
    logits, confidence, predicted = pred["test"]
    scores, matrix = classification_scores(logits, labels, len(classes))
    ood = [row for row in rows if row["split"] == "ood_test"]
    ood_by_kind = {}
    for kind in sorted({row["kind"] for row in ood}):
        matching = [row for row in ood if row["kind"] == kind]
        false_accepts = sum(row["accepted"] for row in matching)
        ood_by_kind[kind] = {
            "total": len(matching), "false_accepts": false_accepts,
            "false_acceptance_rate": false_accepts / len(matching),
        }
    result = {
        **scores,
        "ood_by_kind": ood_by_kind,
        "selective": at_threshold(
            confidence, predicted == labels, pred["ood_test"][1], validation["threshold"],
        ),
        "reference_audit": reference_audit(rows, catalog),
    }
    return result, matrix.tolist(), rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_matrix(path, classes, matrix):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *classes])
        writer.writerows([name, *row] for name, row in zip(classes, matrix))


def plot_matrix(path, classes, matrix):
    from matplotlib import pyplot as plt
    import numpy as np

    figure, axis = plt.subplots(figsize=(max(8, len(classes) * .63), max(6, len(classes) * .53)))
    values = np.asarray(matrix)
    image = axis.imshow(values, cmap="Greens", aspect="equal")
    labels = [name.split()[0][0] + ". " + " ".join(name.split()[1:]) for name in classes]
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Предсказанный вид")
    axis.set_ylabel("Фактический вид")
    axis.set_title("Матрица ошибок · тестовая выборка")
    for row, column in zip(*np.nonzero(values)):
        value = values[row, column]
        axis.text(column, row, str(value), ha="center", va="center",
                  color="white" if value > values.max() * .6 else "#223428")
    figure.colorbar(image, ax=axis, label="Число фотографий")
    figure.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(figure)


def sample_cases(rows):
    known = [row for row in rows if row["split"] == "test" and row["accepted"] and row["correct"]]
    unknown = [row for row in rows if row["split"] == "ood_test" and not row["accepted"]]
    unknown_fungi = [row for row in unknown if row["kind"] == "unknown_fungus"]
    errors = [row for row in rows if row["split"] == "test" and not row["correct"]]
    similar = [
        row for row in errors if row["taxon"].split()[0] == row["predicted_taxon"].split()[0]
    ]
    return {
        "known": max(known, key=lambda row: row["confidence"], default=None),
        "unknown": min(unknown_fungi or unknown, key=lambda row: row["confidence"], default=None),
        "confusion": max(similar or errors, key=lambda row: row["confidence"], default=None),
    }


def export(network, checkpoint, validation, output):
    network.cpu().eval()
    metadata = {
        **checkpoint["preprocessing"], "classes": checkpoint["classes"],
        "temperature": validation["temperature"], "threshold": validation["threshold"],
        "variant": checkpoint["variant"], "manifest_sha256": checkpoint["manifest_sha256"],
    }
    image = torch.zeros(1, 3, metadata["input_size"], metadata["input_size"])
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(network, image))
        observed = traced(image)
        assert observed.shape == (1, len(metadata["classes"]))
        assert torch.allclose(observed, network(image), atol=1e-4, rtol=1e-4), "Экспорт изменил выход модели"
    traced.save(str(output / "model.pt"))
    metadata["model_sha256"] = hashlib.sha256((output / "model.pt").read_bytes()).hexdigest()
    write_json(output / "model.json", metadata)


def evaluate(args):
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    records, classes = load_manifest(args.manifest, args.data_root)
    checksum = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    checkpoints = {
        variant: torch.load(args.runs / (variant + ".pt"), map_location="cpu", weights_only=True)
        for variant in VARIANTS
    }
    for checkpoint in checkpoints.values():
        if checkpoint["classes"] != classes or checkpoint["manifest_sha256"] != checksum:
            raise ValueError("Манифест или список видов отличается от использованного для обучения.")
        if checkpoint["preprocessing"] != checkpoints[VARIANTS[0]]["preprocessing"]:
            raise ValueError("Параметры подготовки снимков для моделей различаются.")
    catalog = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog else {}
    if catalog and not set(classes).issubset(catalog):
        raise ValueError("В справочнике отсутствуют виды из манифеста.")
    networks = {variant: model_from(checkpoint, device) for variant, checkpoint in checkpoints.items()}
    prefix = shared_prefix(networks)
    transform = inference_transform(checkpoints[VARIANTS[0]]["preprocessing"])
    args.output.mkdir(parents=True, exist_ok=True)

    def cache_splits(splits):
        return {
            split: cache_features(prefix, DataLoader(Photos(args.data_root, records[split], classes, transform),
                                                      batch_size=args.batch_size), device, split)
            for split in splits
        }

    validation_data = cache_splits(("val", "ood_val"))
    validation = {
        variant: validate(checkpoints[variant], validation_data, networks[variant], args, device)
        for variant in VARIANTS
    }
    chosen = max(VARIANTS, key=lambda variant: (
        validation[variant]["selection"]["balanced_objective"], validation[variant]["macro_f1"],
    ))
    print(f"По валидации выбрана {chosen}, порог {validation[chosen]['threshold']:.4f}.", flush=True)

    # Read test pixels only after both thresholds and the deployment model are fixed.
    test_data = cache_splits(("test", "ood_test"))
    results = {}
    for variant in VARIANTS:
        scores, matrix, rows = test(
            checkpoints[variant], test_data, networks[variant], validation[variant],
            records, catalog, args, device,
        )
        print(f"{variant}: test macro-F1={scores['macro_f1']:.3f}, top-1={scores['top1']:.3f}", flush=True)
        write_csv(args.output / f"predictions-{variant}.csv", rows)
        write_matrix(args.output / f"confusion-{variant}.csv", classes, matrix)
        results[variant] = {"validation": validation[variant], "test": scores, "confusion": matrix}
        if variant == chosen:
            write_json(args.output / "examples.json", sample_cases(rows))
            if args.plot:
                plot_matrix(args.output / "confusion.png", classes, matrix)
    export(networks[chosen], checkpoints[chosen], validation[chosen], args.output)
    write_json(args.output / "evaluation.json", {
        "manifest_sha256": checksum, "classes": classes, "selected_variant": chosen,
        "selection_rule": "mean(known_correct_and_accepted_rate, unknown_rejection_rate) on validation",
        "variants": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--plot", action="store_true", help="Построить PNG матрицы ошибок (matplotlib).")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("Размер пакета и число потоков должны быть положительными.")
    evaluate(args)


if __name__ == "__main__":
    main()
