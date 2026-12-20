import hashlib
import os
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .paths import ROOT, hash_file, project_path
from .sampling import class_index, index_image_folder

MODELS = {
    "deit_tiny": ("deit_tiny_patch16_224.fb_in1k", "deit_tiny_patch16_224-a1311bcf.pth", "a1311bcf"),
    "deit_small": ("deit_small_patch16_224.fb_in1k", "deit_small_patch16_224-cd65a155.pth", "cd65a155"),
    "swin_tiny": ("swin_tiny_patch4_window7_224.ms_in1k", "swin_tiny_patch4_window7_224.pth", None),
}


class ImageDataset(Dataset):
    def __init__(self, root, records, transform):
        self.root = Path(root)
        self.records = records
        self.transform = transform

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record.path) as image:
            image = self.transform(image.convert("RGB"))
        return image, record.label

    def __len__(self):
        return len(self.records)


def loader(root, records, transform, batch_size, device, workers=0):
    return DataLoader(
        ImageDataset(root, records, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )


def open_dataset(root, *, full=True):
    root = Path(root).resolve()
    if not (root / "train").is_dir() or not (root / "val").is_dir():
        raise FileNotFoundError(f"Expected ImageNet train/ and val/ class directories under {root}")
    classes = class_index(root)
    train = index_image_folder(root, "train", class_to_idx=classes)
    val = index_image_folder(root, "val", class_to_idx=classes)
    if {sample.label for sample in val} != set(classes.values()):
        raise ValueError("Training and validation class IDs differ")
    if full and (len(train), len(val), len(classes)) != (1_281_167, 50_000, 1000):
        raise ValueError(
            f"Expected ImageNet-1K, found {len(train)} train, {len(val)} val and {len(classes)} classes"
        )
    return root, train, val


def model_and_transform(name, *, seed, smoke=False):
    import timm
    from timm.data import create_transform, resolve_model_data_config

    model_name, filename, expected_prefix = MODELS[name]
    torch.manual_seed(seed)
    if smoke:
        size = 64 if name == "swin_tiny" else 32
        model = timm.create_model(model_name, pretrained=False, img_size=size)
        weight_hash = f"random:{seed}:{size}"
    else:
        weights = Path(os.environ.get("VIT_WEIGHTS", ROOT / "weights")) / filename
        if not weights.is_file():
            raise FileNotFoundError(f"Missing pretrained weights: {weights}")
        weight_hash = hash_file(weights)
        if expected_prefix and not weight_hash.startswith(expected_prefix):
            raise ValueError(f"Pretrained weight checksum mismatch: {filename}")
        model = timm.create_model(
            model_name, pretrained=True, pretrained_cfg_overlay={"file": str(weights)}
        )
    config = resolve_model_data_config(model)
    if smoke:
        config.update(input_size=(3, size, size), crop_pct=1.0)
    return model.eval(), create_transform(**config, is_training=False), weight_hash


def dataset_fingerprint(train, val):
    digest = hashlib.sha256()
    for sample in chain(train, val):
        digest.update(f"{sample.label}\t{sample.path}\n".encode())
    return digest.hexdigest()


def create_fixture(root):
    root = project_path(root)
    rng = np.random.default_rng(3407)
    for split, count in (("train", 12), ("val", 3)):
        for label in range(4):
            folder = root / split / f"n{label:08d}"
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                path = folder / f"{index:02}.png"
                image = rng.integers(0, 160, (72, 72, 3), dtype=np.uint8)
                image[:, label * 12 : (label + 1) * 12, label % 3] += 96
                if not path.is_file():
                    Image.fromarray(image).save(path)
    return root
