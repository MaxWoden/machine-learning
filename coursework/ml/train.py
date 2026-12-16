"""Train a frozen ResNet-18 head and then fine-tune the last residual block."""

import argparse
import hashlib
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from .common import (
    Photos,
    classification_scores,
    inference_transform,
    load_manifest,
    preprocessing,
    training_transform,
    write_json,
)


def device_for(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS недоступен. Запустите с --device cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Запустите с --device cpu.")
    return torch.device(requested)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cache_features(extractor, loader, device, label):
    features, targets = [], []
    with torch.no_grad():
        for index, (images, labels) in enumerate(loader, 1):
            features.append(extractor(images.to(device)).cpu())
            targets.append(labels)
            if index == len(loader) or index % 20 == 0:
                print(f"{label}: {index}/{len(loader)} пакетов", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(targets))


def classifier(network):
    return nn.Sequential(network.avgpool, nn.Flatten(), network.fc)


def fit(network, layers, train_data, val_data, args, device, stage, epochs, lr):
    network.eval()
    layers = layers.to(device)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    parameters = [parameter for parameter in layers.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    top_score = None
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        layers.train()
        train_loss = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = labels.to(device)
            loss = F.cross_entropy(layers(features.to(device)), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
        layers.eval()
        with torch.no_grad():
            logits = torch.cat([layers(features.to(device)).cpu() for features, _ in val_loader])
        labels = val_data.tensors[1]
        scores, _ = classification_scores(logits, labels, network.fc.out_features)
        val_loss = F.cross_entropy(logits, labels).item()
        candidate = (scores["macro_f1"], -val_loss)
        if top_score is None or candidate > top_score:
            top_score = candidate
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        history.append({
            "epoch": epoch, "train_loss": train_loss / len(train_data),
            "val_loss": val_loss, **scores,
        })
        print(f"{stage} {epoch}/{epochs}: val macro-F1={scores['macro_f1']:.3f}, top-1={scores['top1']:.3f}", flush=True)
    network.load_state_dict(best_state)
    return best_state, history


def train(args):
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    records, classes = load_manifest(args.manifest, args.data_root)
    metadata = preprocessing(args.image_size)
    train_set = Photos(args.data_root, records["train"], classes, training_transform(metadata))
    val_set = Photos(args.data_root, records["val"], classes, inference_transform(metadata))
    if args.imagenet_weights:
        network = resnet18(weights=None)
        network.load_state_dict(torch.load(args.imagenet_weights, map_location="cpu", weights_only=True))
        imagenet_source = {"sha256": hashlib.sha256(args.imagenet_weights.read_bytes()).hexdigest()}
    else:
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        imagenet_source = {"url": ResNet18_Weights.IMAGENET1K_V1.url}
    network.fc = nn.Linear(network.fc.in_features, len(classes))
    network.to(device).eval()
    network.requires_grad_(False)
    network.fc.requires_grad_(True)

    # The prefix is frozen in both experiments. Cache identical inputs once so neither
    # run has to repeat feature extraction, and the two runs see the same augmented photos.
    prefix = nn.Sequential(*list(network.children())[:-3])
    print(f"Устройство {device}. Всего {len(classes)} видов, {len(train_set)} train, {len(val_set)} val.", flush=True)
    train_prefix = cache_features(prefix, DataLoader(train_set, batch_size=args.batch_size), device, "train: слои 1–3")
    val_prefix = cache_features(prefix, DataLoader(val_set, batch_size=args.batch_size), device, "val: слои 1–3")
    pooled_features = nn.Sequential(network.layer4, network.avgpool, nn.Flatten())
    train_head = cache_features(pooled_features, DataLoader(train_prefix, batch_size=args.batch_size), device, "train: замороженная основа")
    val_head = cache_features(pooled_features, DataLoader(val_prefix, batch_size=args.batch_size), device, "val: замороженная основа")

    args.runs.mkdir(parents=True, exist_ok=True)
    checksums = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    shared = {
        "classes": classes, "preprocessing": metadata, **checksums,
        "seed": args.seed, "imagenet_weights": imagenet_source,
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "device": str(device), "batch_size": args.batch_size,
    }
    states, baseline_report = fit(
        network, network.fc, train_head, val_head, args, device, "frozen_head", args.head_epochs, args.head_lr,
    )
    torch.save({"state_dict": states, "variant": "frozen_head", **shared}, args.runs / "frozen_head.pt")
    network.layer4.requires_grad_(True)
    states, finetune_report = fit(
        network, nn.Sequential(network.layer4, classifier(network)), train_prefix, val_prefix,
        args, device, "finetuned", args.finetune_epochs, args.finetune_lr,
    )
    torch.save({"state_dict": states, "variant": "finetuned", **shared}, args.runs / "finetuned.pt")
    write_json(args.runs / "training.json", {
        **shared, "head_lr": args.head_lr, "finetune_lr": args.finetune_lr,
        "frozen_head": baseline_report, "finetuned": finetune_report,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=0.003)
    parser.add_argument("--finetune-lr", type=float, default=0.0003)
    parser.add_argument("--imagenet-weights", type=Path)
    args = parser.parse_args()
    if min(args.head_epochs, args.finetune_epochs, args.batch_size, args.threads) < 1:
        parser.error("Число эпох, размер пакета и число потоков должны быть положительными.")
    if args.image_size < 64 or min(args.head_lr, args.finetune_lr) <= 0:
        parser.error("Размер снимка должен быть не меньше 64, скорости обучения должны быть положительными.")
    train(args)


if __name__ == "__main__":
    main()
