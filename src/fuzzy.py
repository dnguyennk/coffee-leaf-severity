"""Grades a leaf with Mamdani fuzzy rules on the damaged %, how dark the damage is and the number of spots"""
import argparse
import numpy as np
from skimage import measure
from sklearn.metrics import recall_score
from src.data import GRADES, load_leaves
from src.segment import find_damage, read_lab

MIN_SPOT = 20  # In pixels, smaller spots aren't counted
NEAR = 0.15  # A score this close to 1.5, 2.5 or 3.5 is near the boundary between two grades
SCORES = np.linspace(0, 5, 501)

def describe(lab, leaf, damage):
    """Damaged %, how much darker the damage is than the rest of the leaf (in L*), and the number of spots"""
    percent = 100 * damage.sum() / leaf.sum()
    darkness = lab[leaf & ~damage, 0].mean() - lab[damage, 0].mean() if damage.any() else 0
    spots = np.bincount(measure.label(damage).ravel())[1:]
    return percent, darkness, (spots >= MIN_SPOT).sum()

def ramp(x, start, end):
    """Goes from 0 at start to 1 at end"""
    return np.clip((x - start) / (end - start), 0, 1)

def triangle(x, left, peak, right):
    return np.minimum(ramp(x, left, peak), 1 - ramp(x, peak, right))

def fuzzy_score(percent, darkness, spots):
    """Score between 1 and 4 for a leaf that has damage"""
    # Neighbouring sets cross at 5, 10 and 15%, where the dataset changes grade
    very_low = 1 - ramp(percent, 2.5, 7.5)
    low = triangle(percent, 2.5, 7.5, 12.5)
    high = triangle(percent, 7.5, 12.5, 17.5)
    very_high = ramp(percent, 12.5, 17.5)
    dark = ramp(darkness, 20, 40)
    many = ramp(spots, 15, 24)

    # Strength and grade of each rule, AND is the minimum
    rules = [
        (min(very_low, 1 - many), 1),
        (min(very_low, many), 2),
        (min(low, 1 - dark), 2),
        (min(low, dark), 3),
        (min(high, 1 - dark), 3),
        (min(high, dark), 4),
        (very_high, 4),
    ]
    # Cut the triangle of each rule's grade at its strength, keep the maximum, then take the centroid
    shape = np.max([np.minimum(strength, triangle(SCORES, g - 1, g, g + 1)) for strength, g in rules], axis=0)
    return (SCORES * shape).sum() / shape.sum()

def grade(percent, darkness, spots):
    """Grade from 1 to 4, its score, the reason, and whether the score is near a boundary"""
    score = fuzzy_score(percent, darkness, spots)
    final = int(score + 0.5)
    # Start from the grade that the % alone gives, then name the inputs that change it
    base = int(fuzzy_score(percent, 0, 0) + 0.5)
    reason = GRADES[base] + " damage"
    if final != base:
        alone = {"very dark": fuzzy_score(percent, darkness, 0), "many spots": fuzzy_score(percent, 0, spots)}
        named = [name for name, other in alone.items() if int(other + 0.5) != base] or list(alone)
        reason += ", but " + " and ".join(named)
    return final, score, reason, abs(score % 1 - 0.5) < NEAR

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val"], default="val")
    args = parser.parse_args()

    leaves = load_leaves()
    leaves = leaves[leaves["split"] == args.split]
    inputs = []
    for path in leaves["path"]:
        lab = read_lab(path)
        leaf, _, damage = find_damage(lab)
        inputs.append(describe(lab, leaf, damage))

    # A darkness or a spot count of 0 switches off the rules that use it
    versions = {
        "hard thresholds": [np.digitize(p, [5, 10, 15]) + 1 for p, d, n in inputs],
        "fuzzy, only %": [grade(p, 0, 0)[0] for p, d, n in inputs],
        "fuzzy, % and darkness": [grade(p, d, 0)[0] for p, d, n in inputs],
        "fuzzy, % and spots": [grade(p, 0, n)[0] for p, d, n in inputs],
        "fuzzy, all three": [grade(p, d, n)[0] for p, d, n in inputs],
    }
    true = leaves["severity"].values
    sick = leaves["stress"].values > 0  # Grade 0 is the healthy class, so here the true stress decides it
    print(f"{len(leaves)} {args.split} leaves")
    for name, grades in versions.items():
        grades = np.where(sick, grades, 0)
        print(f"{name}: accuracy {np.mean(grades == true):.3f}, within one {np.mean(abs(grades - true) <= 1):.3f}, "
              f"macro recall {recall_score(true, grades, average='macro'):.3f}")

    near = np.array([grade(*x)[3] for x in inputs])[sick]
    right = (versions["fuzzy, all three"] == true)[sick]
    print(f"near a boundary: {near.mean():.1%} of the sick leaves, accuracy {right[near].mean():.3f} (others {right[~near].mean():.3f})")