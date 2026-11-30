"""Grades a leaf from one photo with the CNN, k-means and the fuzzy rules, and compares this with the CNN alone"""
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.cnn import DEVICE, PLAIN, ROOT, build_model, save_confusion, scores
from src.data import GRADES, STRESSES, load_leaves
from src.fuzzy import describe, grade
from src.segment import find_damage, read_lab

def load_cnn(target):
    model = build_model("scratch")  # Random weights, the checkpoint replaces them
    checkpoint = ROOT / "checkpoints" / f"cnn_{target}_pretrained.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()

def predict(model, path):
    """Class that the CNN gives to one photo"""
    image = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    with torch.no_grad():
        return model(PLAIN(image)[None].to(DEVICE)).argmax().item()

def grade_leaf(path, stress_cnn):
    """Result for one photo, and the damage mask"""
    stress = predict(stress_cnn, path)
    lab = read_lab(path)
    leaf, _, damage = find_damage(lab)
    percent, darkness, spots = describe(lab, leaf, damage)
    final, score, reason, near = grade(percent, darkness, spots)
    if stress == 0:
        # Grade 0 is the healthy class, so the CNN alone decides it
        final, score, reason, near = 0, 0, "the CNN finds a healthy leaf", False
    elif not damage.any():
        reason = f"k-means finds no damage, but the CNN finds {STRESSES[stress]}"
    result = {"stress": stress, "percent": percent, "darkness": darkness, "spots": spots,
              "grade": final, "score": score, "reason": reason, "near": near}
    return result, damage

def evaluate(split):
    leaves = load_leaves()
    stress_cnn, grade_cnn = load_cnn("stress"), load_cnn("severity")
    rows = []
    for row in leaves[leaves["split"] == split].itertuples():
        result, _ = grade_leaf(row.path, stress_cnn)
        rows.append({"id": row.id, "true_stress": row.stress, "true_grade": row.severity, **result,
                     "hard_grade": np.digitize(result["percent"], [5, 10, 15]) + 1 if result["stress"] else 0,
                     "cnn_grade": predict(grade_cnn, row.path)})
    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "results" / f"pipeline_{split}.csv", index=False)

    true = results["true_grade"].values
    print(f"{len(results)} {split} leaves, stress accuracy {np.mean(results['stress'] == results['true_stress']):.4f}")
    for name, column in [("hard thresholds", "hard_grade"), ("fuzzy", "grade"), ("CNN alone", "cnn_grade")]:
        grades = results[column].values
        s = scores(true, grades, ordinal=True)
        print(f"{name}: accuracy {s['accuracy']:.4f} ({np.sum(grades == true)}/{len(true)}), within one {s['within_one']:.4f}, "
              f"macro recall {s['recall']:.3f}, macro F1 {s['f1']:.3f}")
        if column == "grade":
            save_confusion(s["confusion"], GRADES, ROOT / "results" / f"pipeline_{split}_confusion.png")

    sick = results[results["stress"] > 0]
    right = sick["grade"] == sick["true_grade"]
    print(f"near a boundary: {sick['near'].mean():.1%} of the sick leaves, "
          f"accuracy {right[sick['near']].mean():.3f} (others {right[~sick['near']].mean():.3f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", nargs="?", help="photo to grade, without it all val leaves are graded")
    parser.add_argument("--test", action="store_true", help="grade the 252 test leaves, only once everything is fixed")
    args = parser.parse_args()

    if args.photo:
        result, _ = grade_leaf(args.photo, load_cnn("stress"))
        print(f"{STRESSES[result['stress']]}, {result['percent']:.1f}% damaged, "
              f"grade {result['grade']} ({GRADES[result['grade']]}): {result['reason']}")
        if result["near"]:
            print(f"The score is {result['score']:.2f}, which is near the boundary between two grades")
    else:
        evaluate("test" if args.test else "val")