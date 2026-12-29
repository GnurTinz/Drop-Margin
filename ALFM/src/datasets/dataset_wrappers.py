"""Wrapper functions to standardize vision datasets."""


import csv
import glob
import io
import os
from collections import defaultdict
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
from PIL import Image

# from bcv.datasets.biology.icpr2020_pollen import ICPR2020Pollen
# from bcv.datasets.cell_biology.bbbc.bbbc048_cell_cycle import BBBC048CellCycleDataset
# from bcv.datasets.cell_biology.iicbu2008_hela import IICBU2008HeLa
# from bcv.datasets.cytology.blood_smear.acevedo_et_al_2020 import BloodSmearDataSet
# from bcv.datasets.cytology.blood_smear.malaria import MalariaDataset
# from bcv.datasets.cytology.pap_smear.hussain_et_al_2019 import Hussain2019Dataset
# from bcv.datasets.cytology.pap_smear.plissiti_et_al_2018 import Plissiti2018Dataset
# from bcv.datasets.dermoscopy.ham10000 import HAM10000Dataset
# from bcv.datasets.fundoscopy.diabetic_retinopathy import DiabeticRetinopathyDataset
# from bcv.datasets.pathology.amyloid_beta.tang_et_al_2019 import AmyloidBeta2019Dataset
# from bcv.datasets.pathology.idr0042_upenn_heart import UPennHeart2018Dataset
# from bcv.datasets.pathology.iicbu2008_lymphoma import IICBU2008Lymphoma
# from bcv.datasets.pathology.kather_et_al_2016 import ColorectalHistologyDataset
# from bcv.datasets.pathology.mhist import MHist
# from bcv.datasets.pathology.patch_camelyon import PatchCamelyonDataSet
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import DTD
from torchvision.datasets import SVHN
from torchvision.datasets import FGVCAircraft
from torchvision.datasets import Flowers102
from torchvision.datasets import Food101
from torchvision.datasets import ImageFolder
from torchvision.datasets import OxfordIIITPet
from torchvision.datasets import Places365
from torchvision.datasets import StanfordCars
from torchvision.datasets import VisionDataset

from ALFM.src.datasets.utils import CustomImageFolder


class Food101ParquetDataset(Dataset[Any]):
    """Read HuggingFace Parquet shards of Food-101 without loading all images into RAM.

    Supports ``train-*.parquet`` (train split) and ``validation-*.parquet`` /
    ``test-*.parquet`` (test split) under ``<root>/food-101/``. Uses lazy per-worker
    row-group caching so sequential DataLoader iteration is fast and pickle-safe on
    Windows (spawn multiprocessing).
    """

    def __init__(
        self,
        parquet_files: List[str],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        import pyarrow.parquet as pq

        self.parquet_files = sorted(parquet_files)
        self.transform = transform

        self._rg_map: List[Tuple[int, int]] = []
        self._rg_ends: List[int] = []
        total = 0

        for f_idx, path in enumerate(self.parquet_files):
            meta = pq.ParquetFile(path).metadata
            for rg_idx in range(meta.num_row_groups):
                total += meta.row_group(rg_idx).num_rows
                self._rg_map.append((f_idx, rg_idx))
                self._rg_ends.append(total)

        self._rg_ends_arr = np.asarray(self._rg_ends, dtype=np.int64)
        self._total = total

        # Lazily populated per worker process (not pickled across DataLoader workers)
        self._cached_key: Optional[Tuple[int, int]] = None
        self._cached_images: Any = None
        self._cached_labels: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cached_key"] = None
        state["_cached_images"] = None
        state["_cached_labels"] = None
        return state

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        if index < 0:
            index += self._total
        if index < 0 or index >= self._total:
            raise IndexError(index)

        pos = int(np.searchsorted(self._rg_ends_arr, index, side="right"))
        start = 0 if pos == 0 else int(self._rg_ends_arr[pos - 1])
        local_idx = index - start
        key = self._rg_map[pos]

        if self._cached_key != key:
            import pyarrow.parquet as pq

            f_idx, rg_idx = key
            table = pq.ParquetFile(self.parquet_files[f_idx]).read_row_group(
                rg_idx, columns=["image", "label"]
            )
            self._cached_images = table["image"]
            self._cached_labels = table["label"]
            self._cached_key = key

        img_entry = self._cached_images[local_idx].as_py()
        raw_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        label = int(self._cached_labels[local_idx].as_py())

        if self.transform is not None:
            img = self.transform(img)

        return img, label


class Food101Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> Any:
        food_dir = os.path.join(root, "food-101")
        split = "train" if train else "test"

        # Prefer local HuggingFace Parquet shards if present in <root>/food-101/
        if os.path.isdir(food_dir) and not os.path.isdir(os.path.join(food_dir, "meta")):
            patterns = ["train-*.parquet"] if train else ["validation-*.parquet", "test-*.parquet"]
            parquet_files: List[str] = []
            for pat in patterns:
                parquet_files.extend(glob.glob(os.path.join(food_dir, pat)))
            if parquet_files:
                return Food101ParquetDataset(parquet_files, transform=transform)

        return Food101(root, split, transform, download=download)


class StanfordCarsWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return StanfordCars(root, split, transform, download=download)


class FGVCAircraftWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "trainval" if train else "test"
        return FGVCAircraft(root, split, transform=transform, download=download)


class DTDWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return DTD(root, split, partition=1, transform=transform, download=download)


class OxfordIIITPetWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "trainval" if train else "test"
        return OxfordIIITPet(
            root, split, target_types="category", transform=transform, download=download
        )


class Flowers102Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return Flowers102(root, split, transform, download=download)


class SVHNWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return SVHN(root, split, transform, download=download)


class DomainNetRealWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        root = os.path.join(root, "domainnet_real")
        file = "real_train.txt" if train else "real_test.txt"
        file = os.path.join(root, file)
        return CustomImageFolder(root, file, transform=transform)


class ImageNet100Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "val"
        root = os.path.join(root, "imagenet100", split)
        return ImageFolder(root, transform=transform)


class Places365Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train-standard" if train else "val"
        if download:  # Check if image archive already extracted
            try:
                Places365(
                    root, split, small=True, transform=transform, download=download
                )
            except RuntimeError:
                download = False
        return Places365(
            root, split, small=True, transform=transform, download=download
        )


class AmyloidBetaBalancedWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return AmyloidBeta2019Dataset(
            root,
            split=split,
            transform=transform,
            download=download,
            balance_classes="rand_under",
        )


class AmyloidBetaUnbalancedWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return AmyloidBeta2019Dataset(
            root,
            split=split,
            transform=transform,
            download=download,
            balance_classes=None,
        )


class BloodSmearWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return BloodSmearDataSet(
            root, split=split, transform=transform, download=download
        )


class CellCycleWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return BBBC048CellCycleDataset(
            root, split=split, transform=transform, download=download
        )


class ColonPolypsWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return MHist(root, split=split, transform=transform, download=download)


class ColorectalHistologyWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return ColorectalHistologyDataset(
            root, split=split, transform=transform, download=download
        )


class DiabeticRetinopathyWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return DiabeticRetinopathyDataset(
            root, split=split, transform=transform, download=download
        )


HAM10000_CLASSES: Tuple[str, ...] = (
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
)


def _find_ham10000_root(root: str) -> str:
    """Locate the directory containing ``HAM10000_metadata.csv``."""
    candidates: List[str] = []
    env_dir = os.environ.get("HAM10000_DIR")
    if env_dir:
        candidates.append(env_dir)
    candidates.extend(
        [
            os.path.join(root, "ham10000"),
            os.path.join(root, "skin-cancer-mnist-ham10000"),
            root,
            "/kaggle/input/skin-cancer-mnist-ham10000",
            "/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000",
        ]
    )
    for base in candidates:
        if base and os.path.isfile(os.path.join(base, "HAM10000_metadata.csv")):
            return base
    # Last-resort scan under /kaggle/input for any attached HAM10000 dataset
    if os.path.isdir("/kaggle/input"):
        for match in glob.glob("/kaggle/input/**/HAM10000_metadata.csv", recursive=True):
            return os.path.dirname(match)
    raise FileNotFoundError(
        "HAM10000_metadata.csv not found. Attach Kaggle dataset "
        "'kmader/skin-cancer-mnist-ham10000' or place files under "
        f"'{os.path.join(root, 'ham10000')}' (or set HAM10000_DIR)."
    )


class HAM10000KaggleDataset(Dataset[Any]):
    """HAM10000 Skin Lesion dataset with leakage-free lesion-grouped 80/20 split.

    Reads ``HAM10000_metadata.csv`` and images from ``HAM10000_images_part_1`` /
    ``HAM10000_images_part_2`` (standard layout of Kaggle
    ``kmader/skin-cancer-mnist-ham10000``). Groups images by ``lesion_id`` before
    stratified splitting so identical lesions never leak across train and test.
    """

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        test_ratio: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.root = _find_ham10000_root(root)
        self.train = train
        self.transform = transform

        # Index all available .jpg/.png images by image_id (filename stem)
        image_index: Dict[str, str] = {}
        for dirpath, _, filenames in os.walk(self.root):
            for fn in filenames:
                low = fn.lower()
                if low.endswith((".jpg", ".jpeg", ".png")):
                    stem = os.path.splitext(fn)[0]
                    image_index[stem] = os.path.join(dirpath, fn)

        class_to_idx = {name: i for i, name in enumerate(HAM10000_CLASSES)}
        lesion_records: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        lesion_class: Dict[str, int] = {}

        meta_path = os.path.join(self.root, "HAM10000_metadata.csv")
        with open(meta_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                image_id = row["image_id"].strip()
                dx = row["dx"].strip().lower()
                lesion_id = row.get("lesion_id", image_id).strip() or image_id
                if dx not in class_to_idx or image_id not in image_index:
                    continue
                label = class_to_idx[dx]
                lesion_records[lesion_id].append((image_index[image_id], label))
                lesion_class[lesion_id] = label

        if not lesion_records:
            raise RuntimeError(
                f"No valid HAM10000 images matched metadata under '{self.root}'."
            )

        # Stratified lesion-level split (deterministic across train=True / train=False)
        rng = np.random.default_rng(seed)
        class_to_lesions: Dict[int, List[str]] = defaultdict(list)
        for lid in sorted(lesion_records.keys()):
            class_to_lesions[lesion_class[lid]].append(lid)

        selected_samples: List[Tuple[str, int]] = []
        for cls_idx in range(len(HAM10000_CLASSES)):
            lids = list(class_to_lesions[cls_idx])
            perm = rng.permutation(len(lids))
            n_test = max(1, int(round(len(lids) * test_ratio))) if len(lids) > 1 else 0
            chosen_idx = perm[n_test:] if train else perm[:n_test]
            for idx in chosen_idx:
                selected_samples.extend(lesion_records[lids[int(idx)]])

        selected_samples.sort(key=lambda item: item[0])
        self.samples = selected_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class HAM10000Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset[Any]:
        return HAM10000KaggleDataset(root=root, train=train, transform=transform)


class HeartFailureWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return UPennHeart2018Dataset(
            root, split=split, transform=transform, download=download
        )


class IICBU2008HeLaWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return IICBU2008HeLa(root, split=split, transform=transform, download=download)


class IICBU2008LymphomaWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return IICBU2008Lymphoma(
            root, split=split, transform=transform, download=download
        )


class MalariaDatasetWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return MalariaDataset(root, split=split, transform=transform, download=download)


class PollenWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return ICPR2020Pollen(root, split=split, transform=transform, download=download)


class PatchCamelyonWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train" if train else "test"
        return PatchCamelyonDataSet(
            root, split=split, transform=transform, download=download
        )


class PapSmear2018Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return Plissiti2018Dataset(
            root, split=split, transform=transform, download=download
        )


class PapSmear2019Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return Hussain2019Dataset(
            root, split=split, transform=transform, download=download
        )
