"""Train and evaluate FusionVITx. Adapted from Train_SPA_main_ryson.py."""

import argparse
import inspect
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import FusionVITx
from DateSet import IndexDS
from utils import AverageMeter, applyPCA, createImageIndex, loadData, reports, splitTrainTestSet


# Patch size, number of PCA components and held-out fraction in the source script.
PRESETS = {"IP": (11, 30, 0.90), "PU": (11, 20, 0.99), "HO": (9, 20, 0.95)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, default="IP")
    parser.add_argument("--flag_test", choices=("train", "test"), default="train")
    parser.add_argument("--data_dir", type=Path, default=Path(os.getenv("MRC_DATA_DIR", "Data")))
    parser.add_argument("--log_dir", type=Path, default=Path("log"))
    parser.add_argument(
        "--checkpoint", type=Path, help="Trusted FusionVITx state dict for test mode"
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca_seed", type=int, default=42, help="Shared across random splits")
    parser.add_argument("--run_mun", "--runs", type=int, default=1)
    parser.add_argument("--epoches", "--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--patches", "--windowSize", type=int)
    parser.add_argument("--K", type=int, help="PCA components")
    parser.add_argument("--test_ratio", type=float)
    parser.add_argument(
        "--rotation",
        choices=("both", "train", "off"),
        default="both",
        help="IndexDS applied random rotations to both splits in the source",
    )
    parser.add_argument("--save_map", action="store_true", help="Export the labeled-pixel map")
    args = parser.parse_args()
    for key, value in zip(("patches", "K", "test_ratio"), PRESETS[args.dataset]):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.patches < 3 or args.patches % 2 == 0:
        parser.error("--patches must be odd and at least 3")
    if min(args.epoches, args.batch_size, args.K, args.run_mun) < 1 or not 0 < args.test_ratio < 1:
        parser.error("Use positive counts and a test ratio strictly between 0 and 1")
    if args.checkpoint and (args.flag_test != "test" or args.run_mun != 1):
        parser.error("--checkpoint requires --flag_test test and a single run")
    return args


def train(model, train_loader, args, device, path):
    model = model.to(device)
    optimizer = optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss().to(device)
    min_loss = float("inf")
    epoches, trainset = args.epoches, train_loader.dataset
    for epoch in range(epoches):
        model.train()
        epoch_losses = AverageMeter()
        with tqdm(total=(len(trainset))) as t:
            t.set_description("epoch:{}/{}".format(epoch, epoches))
            for data in train_loader:
                inputs, labels = data
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                epoch_losses.update(loss.item(), len(inputs))
                t.set_postfix(loss="{:.6f}".format(epoch_losses.avg))
                t.update(len(inputs))
        if not np.isfinite(epoch_losses.avg):
            raise FloatingPointError("Training loss is not finite")
        if min_loss >= epoch_losses.avg:
            min_loss = epoch_losses.avg
            # Source threshold is zero-based. Keep both state dictionaries.
            if epoch <= 100:
                torch.save(model.state_dict(), path / "early.pt")
            torch.save(model.state_dict(), path / "best.pt")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    predictions = []
    for inputs, _ in tqdm(loader, desc="Predict"):
        outputs = model(inputs.to(device))
        predictions.append(outputs.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def save_maps(labels, coords, prediction, path):
    from PIL import Image
    from spectral import spy_colors

    colors = np.asarray(spy_colors, dtype=np.uint8)
    ids = np.zeros(labels.shape, dtype=np.int64)
    ids[tuple(coords.astype(np.int64).T)] = prediction + 1
    path.mkdir(exist_ok=True, parents=True)
    Image.fromarray(colors[ids]).save(path / "prediction.png")
    Image.fromarray(colors[labels.astype(np.int64)]).save(path / "ground_truth.png")
    Image.fromarray((ids == labels).astype(np.uint8) * 255).save(path / "correct.png")


def run(args, X, y, X_index, labels, target_names, classes, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    path = args.log_dir / args.dataset / f"seed_{seed}"
    checkpoint = args.checkpoint or path / "best.pt"
    Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X_index, labels, args.test_ratio, seed)
    if min(len(np.unique(ytrain)), len(np.unique(ytest))) != classes:
        raise ValueError("Adjust --test_ratio to include every class in each split")
    print(f"{args.dataset} | seed {seed} | train {len(ytrain)} | test {len(ytest)}")
    model = FusionVITx(
        classes=classes,
        num_channels=args.K,
        patch_size=args.patches,
        is_pos=2,
        is_trans=1,
        is_cnn=1,
        head=2,
        dim=64,
    ).to(device)
    settings = dict(
        dataset=args.dataset,
        seed=seed,
        patches=args.patches,
        K=args.K,
        test_ratio=args.test_ratio,
        rotation=args.rotation,
        pca_seed=args.pca_seed,
    )
    if args.flag_test == "train":
        path.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists() or (path / "early.pt").exists():
            raise FileExistsError(f"Choose another --log_dir to protect {path}")
        (path / "config.json").write_text(
            json.dumps(
                dict(
                    settings,
                    epochs=args.epoches,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        trainset = IndexDS(Xtrain, ytrain, X, args.patches, augment=args.rotation != "off")
        train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
        train(model, train_loader, args, device, path)
        del train_loader, trainset
    elif not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}. Train first or pass --checkpoint.")
    elif not args.checkpoint:
        previous = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in settings.items()):
            raise ValueError(f"Match preprocessing and split settings in {path / 'config.json'}")

    # PyTorch 1.12 forwards unknown keywords to pickle. Only load trusted checkpoints.
    load_options = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_options["weights_only"] = True
    model.load_state_dict(torch.load(checkpoint, **load_options))
    random.seed(seed)
    testset = IndexDS(Xtest, ytest, X, args.patches, augment=args.rotation == "both")
    test_loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False)
    pred = predict(model, test_loader, device)
    report, matrix, _, _, oa, per_class, aa, kappa = reports(pred, ytest, target_names)
    print(report)
    print(f"OA {oa:.2f}% | AA {aa:.2f}% | kappa x 100 {kappa:.2f}")
    if args.flag_test == "train":
        results = dict(
            OA=oa,
            AA=aa,
            kappa_x100=kappa,
            per_class=per_class.tolist(),
            confusion_matrix=matrix.tolist(),
        )
        (path / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.save_map:
        del test_loader, testset
        allset = IndexDS(X_index, labels, X, args.patches, augment=args.rotation == "both")
        all_loader = DataLoader(allset, batch_size=args.batch_size, shuffle=False)
        save_maps(
            y,
            X_index,
            predict(model, all_loader, device),
            Path("prediction map") / args.dataset / f"seed_{seed}",
        )
    return oa, aa, kappa


def main():
    args = parse_args()
    X, y, target_names, classes = loadData(args.dataset, args.data_dir)
    # As in the training script, one scene-wide PCA fit is shared across splits.
    np.random.seed(args.pca_seed)
    if args.K != X.shape[2]:
        X, _ = applyPCA(X, y, args.K)
    else:
        X = (X - np.min(X)) / (np.max(X) - np.min(X))
    X_index, labels = createImageIndex(X, y)
    scores = []
    for seed in range(args.seed, args.seed + args.run_mun):
        scores.append(run(args, X, y, X_index, labels, target_names, classes, seed))
    if len(scores) > 1:
        for metric, values in zip(("OA", "AA", "kappa x 100"), np.asarray(scores).T):
            print(f"{metric} {values.mean():.2f} ± {values.std():.2f}")


if __name__ == "__main__":
    main()
