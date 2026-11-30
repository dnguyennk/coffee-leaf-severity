"""Finds the damaged part of a leaf by clustering its colours with k-means, and checks it against the masks"""
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure, morphology, segmentation
from skimage.color import rgb2lab
from src.data import load_masked_leaves, read_mask

WIDTH = 512  # Same width as the classification photos
MIN_SATURATION = 0.4  # Chroma / L*, low for the paper and for the shadows on it
K = 5
CUTOFF = 12  # Degrees of hue towards yellow/red, compared with the healthy leaf
OPEN_RADIUS = 2  # In pixels, wide enough to remove specks and thin lines

def read_lab(path):
    image = Image.open(path).convert("RGB")
    height = image.height * WIDTH // image.width
    return rgb2lab(np.asarray(image.resize((WIDTH, height), Image.BILINEAR)))

def leaf_mask(lab):
    colourful = np.hypot(lab[..., 1], lab[..., 2]) > MIN_SATURATION * lab[..., 0]
    regions = measure.label(colourful)
    leaf = regions == np.argmax(np.bincount(regions.ravel())[1:]) + 1  # Keep the biggest region
    holes = morphology.remove_small_holes(leaf, max_size=5000) & ~leaf  # Shiny or pale spots have little colour too
    return leaf | segmentation.clear_border(holes)  # Gaps at the border of the photo are paper, so they stay out

def kmeans(x, k, steps=100):
    centres = [x.mean(axis=0)]
    while len(centres) < k:  # Next centre is the pixel farthest from the others, so small spots get one too
        distance = np.min([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(x[np.argmax(distance)])
    centres = np.array(centres)
    for _ in range(steps):
        # Give each pixel to its nearest centre, then move each centre to the mean of its pixels
        groups = np.argmin(((x[:, None] - centres) ** 2).sum(axis=2), axis=1)
        moved = np.array([x[groups == j].mean(axis=0) if np.any(groups == j) else centres[j] for j in range(k)])
        if np.abs(moved - centres).max() < 0.01:  # Stop when no centre moves more than 0.01 in a* or b*
            break
        centres = moved
    return groups, centres

def find_damage(lab, k=K, cutoff=CUTOFF):
    """Leaf mask, and the damage before and after opening"""
    leaf = leaf_mask(lab)
    groups, centres = kmeans(lab[leaf][:, 1:], k)  # Only a* and b*, so shadows change the result less
    hue = np.degrees(np.arctan2(centres[:, 1], centres[:, 0]))
    healthy_hue = hue[np.argmax(np.bincount(groups, minlength=k))]  # The biggest group is healthy leaf
    damage = np.zeros_like(leaf)
    damage[leaf] = hue[groups] < healthy_hue - cutoff
    cleaned = morphology.opening(damage, morphology.disk(OPEN_RADIUS))
    return leaf, damage, cleaned

def shrink(mask, shape):
    # Nearest neighbour keeps the mask True/False
    return np.asarray(Image.fromarray(mask).resize(shape[::-1], Image.NEAREST))

def evaluate(leaves, k=K, cutoff=CUTOFF):
    """Damaged % from the mask and from k-means for every leaf, with the IoU of the two"""
    rows = []
    for row in leaves.itertuples():
        leaf, damage, cleaned = find_damage(read_lab(row.path), k, cutoff)
        true_leaf, true_damage = (shrink(m, leaf.shape) for m in read_mask(row.mask_path))
        result = {"id": row.id, "true": 100 * true_damage.sum() / true_leaf.sum()}
        for name, found in (("before", damage), ("after", cleaned)):
            union = (found | true_damage).sum()
            result[name] = 100 * found.sum() / leaf.sum()
            result[name + "_iou"] = (found & true_damage).sum() / union if union else np.nan  # 0/0 when both are empty
        rows.append(result)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--cutoff", type=float, default=CUTOFF)
    parser.add_argument("--test", action="store_true", help="use the 75 test masks, only once the settings are fixed")
    args = parser.parse_args()

    masked = load_masked_leaves()
    leaves = masked[masked["split"] == "test"] if args.test else masked[masked["split"] != "test"]
    results = evaluate(leaves, args.k, args.cutoff)
    healthy = results["true"] == 0  # These masks have no damage, so their IoU is left out
    print(f"{len(results)} leaves, {healthy.sum()} with no damage in the mask")
    for name in ("before", "after"):
        error = (results[name] - results["true"]).abs()
        print(f"{name} opening: MAE {error.mean():.2f} points, IoU {results[name + '_iou'][~healthy].mean():.3f}, "
              f"MAE on healthy leaves {error[healthy].mean():.2f}")