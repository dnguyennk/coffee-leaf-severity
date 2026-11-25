"""Loads the labels and masks, and splits the leaves like the authors did"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"

STRESSES = ["healthy", "leaf miner", "rust", "brown leaf spot", "cercospora"]
GRADES = ["healthy", "very low", "low", "high", "very high"]

LEAF_GREEN = (0, 176, 0)
DAMAGE_RED = (255, 0, 0)

def load_leaves():
    """One row per leaf with its labels, image path and split"""
    labels = pd.read_csv(DATA / "classification" / "dataset.csv")
    leaves = pd.DataFrame({
        "id": labels["id"],
        "stress": labels["predominant_stress"],
        "severity": labels["severity"],
        "path": [DATA / "classification" / "leaf" / f"{i}.jpg" for i in labels["id"]],
    })
    leaves["split"] = authors_split(len(leaves))
    return leaves

def authors_split(n):
    # Same split as Esgario et al. so the test set matches theirs
    order = list(range(n))
    np.random.RandomState(150).shuffle(order)
    train_end, val_end = int(np.ceil(0.7 * n)), int(np.ceil(0.85 * n))

    split = np.empty(n, dtype=object)
    split[order[:train_end]] = "train"
    split[order[train_end:val_end]] = "val"
    split[order[val_end:]] = "test"
    return split

def load_masked_leaves():
    """The 500 leaves that have masks"""
    seg = DATA / "segmentation"
    # The folder's own split leaks 75 test leaves, so use the classification split instead
    split_of = load_leaves().set_index("id")["split"]

    rows = []
    for image in sorted(seg.glob("images/*/*.jpg")):
        leaf_id = int(image.stem)
        rows.append({
            "id": leaf_id,
            "path": image,
            "mask_path": seg / "annotations" / image.parent.name / f"{leaf_id}_mask.png",
            "split": split_of.get(leaf_id, "train"),  # 10 of them aren't in dataset.csv
        })
    return pd.DataFrame(rows)

def read_mask(path):
    """Leaf and damage as boolean arrays, the leaf includes the damage"""
    mask = np.asarray(Image.open(path).convert("RGB"))
    damage = np.all(mask == DAMAGE_RED, axis=-1)
    leaf = np.all(mask == LEAF_GREEN, axis=-1) | damage
    return leaf, damage

if __name__ == "__main__":
    print(load_leaves()["split"].value_counts(), "\n")
    print(load_masked_leaves()["split"].value_counts())