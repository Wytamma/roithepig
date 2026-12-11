#!/usr/bin/env python3
"""Prepare a DeepLabCut SuperAnimal model for the roithepig workflow.

SuperAnimal checkpoints are hosted by the DeepLabCut model zoo rather than being
bundled with this package. This script downloads the pose (and, for top-down
models, detector) checkpoints and writes the PyTorch model/test configuration
that ``deeplabcut.analyze_videos`` expects. It is idempotent: existing
checkpoints are reused.

The generated files land in the model project directory described by its
``config.yaml`` (``dlc-models-pytorch/iteration-0/<shuffle>/{train,test}``).
"""
import argparse
from pathlib import Path

import yaml


def download_if_missing(model_name: str, target: Path, target_dir: Path) -> None:
    if target.exists():
        return

    from dlclibrary.dlcmodelzoo.modelzoo_download import download_huggingface_model

    download_huggingface_model(
        model_name=model_name,
        target_dir=str(target_dir),
        rename_mapping={f"{model_name}.pt": target.name},
    )
    if not target.exists():
        raise RuntimeError(f"Failed to download {model_name} to {target}")


def attach_project_metadata(project_config: dict, model_config, pose_config_path: Path):
    """Add project metadata to the pose config.

    DeepLabCut 3.0.0rc10 returns a dict and uses ``add_metadata``; later releases
    return a ``PoseConfig`` built with ``PoseMetadata``.
    """
    if not isinstance(model_config, dict):
        from deeplabcut.pose_estimation_pytorch.config import PoseMetadata

        model_config["metadata"] = PoseMetadata.build(
            project_config, pose_config_path=pose_config_path
        ).to_dict()
        return model_config

    from deeplabcut.pose_estimation_pytorch.config.make_pose_config import add_metadata

    return add_metadata(project_config, model_config, pose_config_path)


def write_pose_config(model_config, path: Path) -> None:
    if hasattr(model_config, "to_yaml"):
        model_config.to_yaml(path)
        return

    with open(path, "w") as file:
        yaml.safe_dump(dict(model_config), file, sort_keys=False)


def make_test_config(model_config, path: Path) -> None:
    try:
        from deeplabcut.pose_estimation_pytorch.config import make_pytorch_test_config
    except ImportError:  # DeepLabCut 3.0.0rc10
        from deeplabcut.pose_estimation_pytorch.config.make_pose_config import (
            make_pytorch_test_config,
        )

    make_pytorch_test_config(
        model_config=model_config, test_config_path=str(path), save=True
    )


def write_training_dataset_metadata(config: dict, shuffle_name: str) -> None:
    from deeplabcut.core.engine import Engine
    from deeplabcut.generate_training_dataset.metadata import (
        DataSplit,
        ShuffleMetadata,
        TrainingDatasetMetadata,
    )

    metadata = TrainingDatasetMetadata.create(config)
    metadata = metadata.add(
        ShuffleMetadata(
            name=shuffle_name,
            train_fraction=config["TrainingFraction"][0],
            index=1,
            engine=Engine.PYTORCH,
            split=DataSplit(train_indices=(), test_indices=()),
        )
    )
    metadata.save()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and configure a DeepLabCut SuperAnimal model."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="DeepLabCut project directory containing config.yaml.",
    )
    parser.add_argument("--dataset", required=True, help="SuperAnimal dataset name.")
    parser.add_argument("--net-name", required=True, help="Pose model name.")
    parser.add_argument("--detector-name", required=True, help="Detector model name.")
    args = parser.parse_args()

    from deeplabcut.core.engine import Engine
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
        load_super_animal_config,
    )
    from deeplabcut.utils import auxiliaryfunctions

    model_dir = args.model_dir.expanduser().resolve()
    config_path = model_dir / "config.yaml"
    with open(config_path) as file:
        config = yaml.safe_load(file)

    # The workflow runs from a checkout, so the project lives next to config.yaml.
    config["project_path"] = str(model_dir)

    shuffle_dir = model_dir / auxiliaryfunctions.get_model_folder(
        trainFraction=config["TrainingFraction"][0],
        shuffle=1,
        cfg=config,
        engine=Engine.PYTORCH,
    )
    train_dir = shuffle_dir / "train"
    test_dir = shuffle_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    pose_snapshot = train_dir / "snapshot-000.pt"
    detector_snapshot = train_dir / "snapshot-detector-000.pt"
    download_if_missing(
        f"{args.dataset}_{args.net_name}", pose_snapshot, train_dir
    )
    download_if_missing(
        f"{args.dataset}_{args.detector_name}", detector_snapshot, train_dir
    )

    pose_config_path = train_dir / "pytorch_config.yaml"
    model_config = load_super_animal_config(
        super_animal=args.dataset,
        model_name=args.net_name,
        detector_name=args.detector_name,
    )
    model_config = attach_project_metadata(config, model_config, pose_config_path)
    model_config["resume_training_from"] = str(pose_snapshot)
    model_config["detector"]["resume_training_from"] = str(detector_snapshot)
    write_pose_config(model_config, pose_config_path)

    make_test_config(model_config, test_dir / "pose_cfg.yaml")
    write_training_dataset_metadata(config, shuffle_dir.name)

    print(f"SuperAnimal model ready in {shuffle_dir}")


if __name__ == "__main__":
    main()
