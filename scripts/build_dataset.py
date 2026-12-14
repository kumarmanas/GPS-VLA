"""Single entrypoint to run dataset builders (RoboMME, VLM subgoal QwenVL, VLM subgoal MemER).

Build RoboMME preprocessed pickle data from raw HDF5 data.
```
uv run python scripts/build_dataset.py --dataset_type robomme_pkl
```

Build VLM subgoal prediction dataset for QwenVL.
```
uv run python scripts/build_dataset.py --dataset_type vlm_subgoal_qwenvl
```

Build VLM subgoal prediction dataset for MemER.
```
uv run python scripts/build_dataset.py --dataset_type vlm_subgoal_memer
```


"""

import argparse
import os
import time

from mme_vla_suite.dataset_builder.build_robomme_dataset import DatasetProcessor
from mme_vla_suite.dataset_builder.build_vlm_subgoal_dataset_memer import (
    DatasetBuilder as MemerDatasetBuilder,
)
from mme_vla_suite.dataset_builder.build_vlm_subgoal_dataset_qwenvl import (
    DatasetBuilder as QwenVLDatasetBuilder,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess raw HDF5 dataset for training"
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="robomme_pkl",
        choices=["robomme_pkl", "vlm_subgoal_qwenvl", "vlm_subgoal_memer"],
        help="Dataset type to build",
    )
    parser.add_argument(
        "--raw_data_path",
        type=str,
        default="data/robomme_data_h5",
        help="Raw HDF5 directory",
    )
    parser.add_argument(
        "--preprocessed_data_path",
        type=str,
        default="data/robomme_preprocessed_data",
        help="Output directory",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Cap episodes per file (default: all)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Write visualization MP4s",
    )
    parser.add_argument(
        "--episode_offset",
        type=int,
        default=0,
        help="First episode id (a second root, e.g. correction data, continues the original numbering)",
    )
    parser.add_argument(
        "--protect",
        action="append",
        default=[],
        help="Dataset roots this builder must never overwrite (repeatable)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and rebuild an existing output directory (without it an existing non-empty one is an error)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    t0 = time.perf_counter()
    if args.dataset_type == "robomme_pkl" and not args.overwrite \
            and os.path.isdir(args.preprocessed_data_path) and os.listdir(args.preprocessed_data_path):
        raise SystemExit(f"{args.preprocessed_data_path} exists and is not empty; pass --overwrite to rebuild it")

    if args.dataset_type == "robomme_pkl":
        processor = DatasetProcessor(
            raw_data_path=args.raw_data_path,
            preprocessed_data_path=args.preprocessed_data_path,
            visualize=args.visualize,
            max_episodes=args.max_episodes,
            episode_offset=args.episode_offset,
            protected_paths=tuple(args.protect),
        )
        processor.run()
    elif args.dataset_type == "vlm_subgoal_qwenvl":
        builder = QwenVLDatasetBuilder(
            raw_data_path=args.raw_data_path,
            preprocessed_data_path=args.preprocessed_data_path,
            max_episodes=args.max_episodes,
            visualize=args.visualize,
            vlm_dir_name="qwenvl",
        )
        builder.run()
    elif args.dataset_type == "vlm_subgoal_memer":
        builder = MemerDatasetBuilder(
            raw_data_path=args.raw_data_path,
            preprocessed_data_path=args.preprocessed_data_path,
            max_episodes=args.max_episodes,
            visualize=args.visualize,
            vlm_dir_name="memer",
        )
        builder.run()
    else:
        raise ValueError(f"Unknown dataset_type: {args.dataset_type}")

    print(f"Time taken: {(time.perf_counter() - t0) / 60:.2f} minutes")
