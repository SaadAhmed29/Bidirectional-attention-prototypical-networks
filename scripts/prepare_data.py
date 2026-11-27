"""Verify the Ravi & Larochelle split and cache miniImageNet as uint8 arrays.

Example:
    python scripts/prepare_data.py --set paths.data_root=/path/to/miniImageNet
"""

from _common import base_parser, config_from_args

from biattn_protonet.data.miniimagenet import SPLITS, build_cache, load_split, validate_split_data


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--workers", type=int, default=8, help="threads used to decode images")
    p.add_argument("--overwrite", action="store_true", help="rebuild the cache even if it exists")
    args = p.parse_args()
    cfg = config_from_args(args)
    if cfg["data"]["synthetic"]:
        print("Synthetic data needs no preparation.")
        return
    build_cache(cfg["paths"]["data_root"], cfg["paths"]["cache_dir"], cfg["data"]["image_size"],
                num_workers=args.workers, overwrite=args.overwrite)
    for split in SPLITS:
        data = load_split(cfg["paths"]["cache_dir"], split, mmap=True)
        validate_split_data(split, data)
        print(f"{split}: {data.num_classes} classes, {len(data.labels)} images, shape {data.images.shape}")


if __name__ == "__main__":
    main()
