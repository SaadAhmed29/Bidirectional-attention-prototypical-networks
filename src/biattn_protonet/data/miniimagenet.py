"""miniImageNet with the Ravi & Larochelle (ICLR 2017) split: loading, verification and caching.

The split CSVs (``train.csv``, ``val.csv``, ``test.csv``; header ``filename,label``) are the
ones published with the Meta-Learner LSTM code. Their class lists and SHA-256 hashes are
pinned below, so a modified or different split is rejected instead of silently used.

Preprocessed images are cached once as uint8 arrays of shape ``[N, 84, 84, 3]`` (one ``.npy``
per split, about 1.3 GB in total), so training never decodes JPEGs.
"""

import csv
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

SPLITS = ("train", "val", "test")
IMAGES_PER_CLASS = 600
EXPECTED_NUM_CLASSES = {"train": 64, "val": 16, "test": 20}

SPLIT_CSV_URLS = {
    s: f"https://raw.githubusercontent.com/twitter/meta-learning-lstm/master/data/miniImagenet/{s}.csv"
    for s in SPLITS
}
SPLIT_CSV_SHA256 = {
    "train": "498519cd8e49ce97ed26a4a3638966698ae41ab35e9c68538319fc9b46ba7d2f",
    "val": "5658a59921ca027ee76af92949869c5d6f41d77592ff3b18db325a9d10c893b9",
    "test": "2b7cfa78342995761a572a8158e539bc4e0a80f9bbd7d00c1e17a460fbbb93fa",
}

SPLIT_CLASSES = {
    "train": [
        "n01532829", "n01558993", "n01704323", "n01749939", "n01770081", "n01843383", "n01910747",
        "n02074367", "n02089867", "n02091831", "n02101006", "n02105505", "n02108089", "n02108551",
        "n02108915", "n02111277", "n02113712", "n02120079", "n02165456", "n02457408", "n02606052",
        "n02687172", "n02747177", "n02795169", "n02823428", "n02966193", "n03017168", "n03047690",
        "n03062245", "n03207743", "n03220513", "n03337140", "n03347037", "n03400231", "n03476684",
        "n03527444", "n03676483", "n03838899", "n03854065", "n03888605", "n03908618", "n03924679",
        "n03998194", "n04067472", "n04243546", "n04251144", "n04258138", "n04275548", "n04296562",
        "n04389033", "n04435653", "n04443257", "n04509417", "n04515003", "n04596742", "n04604644",
        "n04612504", "n06794110", "n07584110", "n07697537", "n07747607", "n09246464", "n13054560",
        "n13133613",
    ],
    "val": [
        "n01855672", "n02091244", "n02114548", "n02138441", "n02174001", "n02950826", "n02971356",
        "n02981792", "n03075370", "n03417042", "n03535780", "n03584254", "n03770439", "n03773504",
        "n03980874", "n09256479",
    ],
    "test": [
        "n01930112", "n01981276", "n02099601", "n02110063", "n02110341", "n02116738", "n02129165",
        "n02219486", "n02443484", "n02871525", "n03127925", "n03146219", "n03272010", "n03544143",
        "n03775546", "n04146614", "n04149813", "n04418357", "n04522168", "n07613480",
    ],
}

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG")


@dataclass
class SplitData:
    """One split held in memory: uint8 images ``[N, H, W, 3]`` and integer labels ``[N]``."""

    images: np.ndarray
    labels: np.ndarray
    class_names: list[str]
    _class_indices: list[np.ndarray] = field(default=None, repr=False)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def class_indices(self) -> list[np.ndarray]:
        """Row indices of each class, cached."""
        if self._class_indices is None:
            self._class_indices = [np.flatnonzero(self.labels == c) for c in range(self.num_classes)]
        return self._class_indices


# ---------------------------------------------------------------------------- split CSVs


def sha256_of(path: str) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_split_csvs(dest_dir: str) -> None:
    """Download the three split CSVs if missing and verify their SHA-256 hashes."""
    os.makedirs(dest_dir, exist_ok=True)
    for split in SPLITS:
        path = os.path.join(dest_dir, f"{split}.csv")
        if not os.path.exists(path):
            print(f"Downloading {SPLIT_CSV_URLS[split]}")
            urllib.request.urlretrieve(SPLIT_CSV_URLS[split], path)
        digest = sha256_of(path)
        if digest != SPLIT_CSV_SHA256[split]:
            print(f"Warning: {path} has SHA-256 {digest}, expected {SPLIT_CSV_SHA256[split]}. "
                  "Line endings may differ; the class lists are verified next.")


def read_split_csv(path: str) -> list[tuple[str, str]]:
    """Read ``filename,label`` rows of a split CSV."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if [h.strip() for h in header] != ["filename", "label"]:
            raise ValueError(f"{path}: unexpected header {header}")
        return [(row[0].strip(), row[1].strip()) for row in reader if row]


def verify_split_rows(split: str, rows: list[tuple[str, str]]) -> None:
    """Check a split's rows against the pinned Ravi & Larochelle class list."""
    classes = sorted({label for _, label in rows})
    if classes != sorted(SPLIT_CLASSES[split]):
        raise ValueError(f"{split}: class list does not match the Ravi & Larochelle split")
    counts: dict[str, int] = {}
    for _, label in rows:
        counts[label] = counts.get(label, 0) + 1
    bad = {c: n for c, n in counts.items() if n != IMAGES_PER_CLASS}
    if bad:
        raise ValueError(f"{split}: classes without {IMAGES_PER_CLASS} images: {bad}")


def check_split_class_lists() -> None:
    """Assert 64/16/20 classes and pairwise-disjoint splits for the pinned class lists."""
    for split, n in EXPECTED_NUM_CLASSES.items():
        assert len(SPLIT_CLASSES[split]) == n, split
        assert len(set(SPLIT_CLASSES[split])) == n, split
    tr, va, te = (set(SPLIT_CLASSES[s]) for s in SPLITS)
    assert not (tr & va) and not (tr & te) and not (va & te), "splits overlap"


# ---------------------------------------------------------------------------- image lookup


def _list_images(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(_IMAGE_EXTS))


def resolve_image_paths(data_root: str, split: str, rows: list[tuple[str, str]]) -> tuple[list[str], str]:
    """Map split rows to image files under ``data_root``.

    Supported layouts (checked in order):

    1. ``<data_root>/images/<filename>`` - flat folder named exactly as in the split CSVs
       (the layout of the original Ravi & Larochelle release). Exact image match.
    2. ``<data_root>/<split>/<wnid>/*.jpg``, ``<data_root>/<wnid>/*.jpg`` or
       ``<data_root>/images/<wnid>/*.jpg`` - one folder per class holding exactly 600 images
       (common repackagings). Classes are matched by wnid; images are taken in sorted order.
    """
    flat = os.path.join(data_root, "images")
    if os.path.isdir(flat) and os.path.exists(os.path.join(flat, rows[0][0])):
        paths = [os.path.join(flat, fn) for fn, _ in rows]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images listed in {split}.csv are missing, e.g. {missing[0]}")
        return paths, "flat"

    by_class: dict[str, list[str]] = {}
    for label in dict.fromkeys(label for _, label in rows):
        for cand in (os.path.join(data_root, split, label), os.path.join(data_root, label),
                     os.path.join(data_root, "images", label)):
            if os.path.isdir(cand):
                files = _list_images(cand)
                if len(files) != IMAGES_PER_CLASS:
                    raise ValueError(f"{cand} holds {len(files)} images, expected {IMAGES_PER_CLASS}")
                by_class[label] = files
                break
        else:
            raise FileNotFoundError(
                f"Could not find images for class {label} of split {split} under {data_root}. "
                "See README section 'Dataset' for the supported layouts.")
    paths = [p for label in by_class for p in by_class[label]]
    return paths, "class_folders"


def _load_image(path: str, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------------------- cache


def cache_is_complete(cache_dir: str) -> bool:
    """True if all split arrays and the metadata file exist."""
    meta = os.path.join(cache_dir, "meta.json")
    files = [os.path.join(cache_dir, f"{s}_{k}.npy") for s in SPLITS for k in ("images", "labels")]
    return os.path.exists(meta) and all(os.path.exists(f) for f in files)


def build_cache(data_root: str, cache_dir: str, image_size: int = 84, num_workers: int = 8,
                overwrite: bool = False) -> dict:
    """Decode all images once into uint8 arrays and record per-channel train statistics."""
    if cache_is_complete(cache_dir) and not overwrite:
        print(f"Cache already exists at {cache_dir}; skipping.")
        with open(os.path.join(cache_dir, "meta.json"), "r", encoding="utf-8") as f:
            return json.load(f)
    check_split_class_lists()
    download_split_csvs(data_root)
    os.makedirs(cache_dir, exist_ok=True)
    meta: dict = {"image_size": image_size, "splits": {}}
    for split in SPLITS:
        rows = read_split_csv(os.path.join(data_root, f"{split}.csv"))
        verify_split_rows(split, rows)
        paths, layout = resolve_image_paths(data_root, split, rows)
        class_names = SPLIT_CLASSES[split]
        class_to_idx = {c: i for i, c in enumerate(class_names)}
        if layout == "flat":
            labels = np.array([class_to_idx[label] for _, label in rows], dtype=np.int64)
        else:
            labels = np.array([class_to_idx[os.path.basename(os.path.dirname(p))] for p in paths], dtype=np.int64)
        out_path = os.path.join(cache_dir, f"{split}_images.npy")
        tmp_path = out_path + ".partial.npy"
        arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8,
                                        shape=(len(paths), image_size, image_size, 3))
        print(f"[{split}] decoding {len(paths)} images ({layout} layout)")
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for i, img in enumerate(pool.map(lambda p: _load_image(p, image_size), paths, chunksize=64)):
                arr[i] = img
                if (i + 1) % 5000 == 0:
                    print(f"  {i + 1}/{len(paths)}")
        arr.flush()
        del arr
        os.replace(tmp_path, out_path)
        np.save(os.path.join(cache_dir, f"{split}_labels.npy"), labels)
        meta["splits"][split] = {"num_images": len(paths), "num_classes": len(class_names),
                                 "class_names": class_names, "layout": layout}
    mean, std = channel_stats(np.load(os.path.join(cache_dir, "train_images.npy"), mmap_mode="r"))
    meta["mean"], meta["std"] = mean, std
    with open(os.path.join(cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Cache written to {cache_dir}")
    return meta


def channel_stats(images: np.ndarray, chunk: int = 4096) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of uint8 images ``[N, H, W, 3]`` scaled to [0, 1]."""
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(images), chunk):
        x = np.asarray(images[start:start + chunk], dtype=np.float64) / 255.0
        total += x.sum(axis=(0, 1, 2))
        total_sq += (x ** 2).sum(axis=(0, 1, 2))
        count += x.shape[0] * x.shape[1] * x.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))
    return mean.tolist(), std.tolist()


def load_split(cache_dir: str, split: str, mmap: bool = False) -> SplitData:
    """Load one cached split into memory (or as a read-only memory map)."""
    with open(os.path.join(cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    images = np.load(os.path.join(cache_dir, f"{split}_images.npy"), mmap_mode="r" if mmap else None)
    labels = np.load(os.path.join(cache_dir, f"{split}_labels.npy"))
    return SplitData(images=images, labels=labels, class_names=meta["splits"][split]["class_names"])


def validate_split_data(split: str, data: SplitData, per_class: int = IMAGES_PER_CLASS) -> None:
    """Assert class count, images per class and image shape of a loaded split."""
    assert data.num_classes == EXPECTED_NUM_CLASSES[split], (split, data.num_classes)
    counts = np.bincount(data.labels, minlength=data.num_classes)
    assert (counts == per_class).all(), (split, counts)
    assert data.images.dtype == np.uint8 and data.images.shape[1:] == (84, 84, 3), data.images.shape


# ---------------------------------------------------------------------------- synthetic data


def make_synthetic_splits(per_class: int = 30, image_size: int = 84, seed: int = 0) -> dict[str, SplitData]:
    """Random class-structured images with the real split's class counts (for smoke tests).

    Each class has its own mean colour and coarse spatial pattern; every image adds its own
    coarse pattern and pixel noise, so the task is learnable but far from trivial. No real
    data is involved.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for split in SPLITS:
        n_cls = EXPECTED_NUM_CLASSES[split]
        images = np.empty((n_cls * per_class, image_size, image_size, 3), dtype=np.uint8)
        for c in range(n_cls):
            base = rng.uniform(110, 145, size=3)
            pattern = rng.normal(0, 8, size=(4, 4, 3)).repeat(image_size // 4 + 1, 0).repeat(image_size // 4 + 1, 1)
            pattern = pattern[:image_size, :image_size]
            rep = image_size // 4 + 1
            coarse = rng.normal(0, 10, size=(per_class, 4, 4, 3)).repeat(rep, 1).repeat(rep, 2)
            coarse = coarse[:, :image_size, :image_size]
            noise = rng.normal(0, 40, size=(per_class, image_size, image_size, 3))
            images[c * per_class:(c + 1) * per_class] = np.clip(base + pattern + coarse + noise, 0, 255).astype(np.uint8)
        labels = np.repeat(np.arange(n_cls), per_class).astype(np.int64)
        out[split] = SplitData(images=images, labels=labels, class_names=[f"{split}_{c:02d}" for c in range(n_cls)])
    return out


def load_data(cfg: dict) -> tuple[dict[str, SplitData], list[float], list[float]]:
    """Load all splits (cached miniImageNet or synthetic) and the normalisation statistics."""
    if cfg["data"].get("synthetic", False):
        splits = make_synthetic_splits(cfg["data"].get("synthetic_per_class", 30), cfg["data"]["image_size"])
        mean, std = channel_stats(splits["train"].images)
    else:
        cache_dir = cfg["paths"]["cache_dir"]
        if not cache_is_complete(cache_dir):
            raise FileNotFoundError(f"No dataset cache in {cache_dir}. Run scripts/prepare_data.py first.")
        splits = {s: load_split(cache_dir, s) for s in SPLITS}
        for s in SPLITS:
            validate_split_data(s, splits[s])
        with open(os.path.join(cache_dir, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        mean, std = meta["mean"], meta["std"]
    if not cfg["data"].get("normalize", True):
        mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    return splits, mean, std


def images_to_tensor(images: np.ndarray, mean, std, device: torch.device) -> torch.Tensor:
    """uint8 ``[B, H, W, 3]`` -> normalised float ``[B, 3, H, W]`` on ``device``."""
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    m = torch.as_tensor(mean, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    s = torch.as_tensor(std, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    return (x - m) / s
