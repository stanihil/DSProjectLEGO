#!/usr/bin/env python3
"""Generate and train Ultralytics YOLO detection K-fold cross-validation runs.

The original dataset's train and val images are pooled and divided into folds.
The test split is deliberately excluded. Fold lists reference the original
images, so the dataset is not copied.

Example:

    python projectV1/backend/object_detection/k_fold.py \
        --data projectV1/dataset/object_det/data.yaml \
        --model yolo26s.pt --epochs 100 --device mps

Use ``--prepare-only`` to generate the fold files without starting training.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import KFold
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parents[1] / "dataset" / "object_det" / "data.yaml"


def create_folds(
    yaml_file: Path,
    output_dir: Path | None,
    n_splits: int,
    seed: int,
) -> tuple[list[Path], Path]:
    """Create fold image lists, dataset YAMLs, and split reports."""
    data = check_det_dataset(str(yaml_file))
    dataset_path = Path(data["path"])

    sources: list[str] = []
    for split in ("train", "val"):
        source = data.get(split)
        if source:
            sources.extend(source if isinstance(source, list) else [source])
    if not sources:
        raise ValueError(f"No train or val images found in {yaml_file}")

    dataset = YOLODataset(sources, data=data, augment=False)
    image_labels: dict[Path, dict] = {}
    for image_file, label in zip(dataset.im_files, dataset.labels):
        image_labels.setdefault(Path(image_file).resolve(), label)

    images = list(image_labels)
    if len(images) < n_splits:
        raise ValueError(
            f"KFold needs at least {n_splits} images, but found {len(images)}"
        )

    raw_names = data["names"]
    names = (
        {int(class_id): name for class_id, name in raw_names.items()}
        if isinstance(raw_names, dict)
        else dict(enumerate(raw_names))
    )
    class_ids = sorted(names)
    labels_df = pd.DataFrame(0.0, columns=class_ids, index=images)

    for image, label in image_labels.items():
        counts = Counter(label["cls"].flatten().astype(int))
        unknown_classes = set(counts) - set(class_ids)
        if unknown_classes:
            raise ValueError(
                f"Image {image} contains class IDs not declared in the YAML: "
                f"{sorted(unknown_classes)}"
            )
        for class_id, count in counts.items():
            labels_df.at[image, class_id] = count

    output_dir = (
        output_dir or dataset_path.parent / f"{n_splits}-Fold_Cross-val"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_names = [f"split_{index}" for index in range(1, n_splits + 1)]
    folds_df = pd.DataFrame(index=labels_df.index, columns=fold_names)
    dataset_yamls: list[Path] = []
    label_distribution = pd.DataFrame(index=fold_names, columns=class_ids)

    for fold_number, (train_indices, val_indices) in enumerate(
        kfold.split(labels_df), start=1
    ):
        fold_name = f"split_{fold_number}"
        folds_df.iloc[train_indices, fold_number - 1] = "train"
        folds_df.iloc[val_indices, fold_number - 1] = "val"

        for partition, indices in (
            ("train", train_indices),
            ("val", val_indices),
        ):
            split_images = labels_df.index[indices]
            image_list = "\n".join(str(image) for image in split_images)
            (output_dir / f"{fold_name}_{partition}.txt").write_text(
                f"{image_list}\n", encoding="utf-8"
            )

        dataset_yaml = output_dir / f"{fold_name}.yaml"
        with dataset_yaml.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                {
                    "path": str(output_dir),
                    "train": f"{fold_name}_train.txt",
                    "val": f"{fold_name}_val.txt",
                    "names": names,
                },
                file,
                sort_keys=False,
            )
        dataset_yamls.append(dataset_yaml)

        train_totals = labels_df.iloc[train_indices].sum()
        val_totals = labels_df.iloc[val_indices].sum()
        label_distribution.loc[fold_name] = val_totals / (train_totals + 1e-7)

    folds_df.to_csv(output_dir / "kfold_datasplit.csv")
    label_distribution.to_csv(output_dir / "kfold_label_distribution.csv")
    print(f"Created {n_splits} folds with {len(images)} unique images in {output_dir}")
    return dataset_yamls, output_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create and train Ultralytics YOLO detection K-fold splits."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Detection data YAML")
    parser.add_argument("--model", default="yolo26s.pt", help="Initial weights or model name")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--seed", type=int, default=20, help="Seed for reproducible fold assignments")
    parser.add_argument("--out", type=Path, default=None, help="Directory for generated folds")
    parser.add_argument("--project", type=Path, default=None, help="Directory for training runs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0, cpu, or mps")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate fold files without training models",
    )
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")

    dataset_yamls, output_dir = create_folds(
        args.data.resolve(), args.out, args.folds, args.seed
    )
    if args.prepare_only:
        return 0

    project = (args.project or output_dir / "runs").resolve()
    for fold_number, dataset_yaml in enumerate(dataset_yamls, start=1):
        print(f"\nTraining fold {fold_number}/{args.folds}: {dataset_yaml}")
        model = YOLO(args.model, task="detect")
        results = model.train(
            data=str(dataset_yaml),
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(project),
            name=f"fold_{fold_number}",
            seed=args.seed,
        )
        print(f"Fold {fold_number} validation metrics: {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
