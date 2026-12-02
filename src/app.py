"""Demo page that grades the leaf in a photo"""
import gradio as gr
import numpy as np
from PIL import Image
from src.data import GRADES, STRESSES, load_leaves
from src.pipeline import grade_leaf, load_cnn, predict

# Test leaves, one of each stress, then two that the system gets wrong
EXAMPLES = [14, 26, 706, 295, 535, 124, 767]
STRESS_CNN, GRADE_CNN = load_cnn("stress"), load_cnn("severity")

def show(path):
    """Photo with the damage in red, and the results as a table"""
    if path is None:
        return None, ""
    try:
        result, damage = grade_leaf(path, STRESS_CNN)
    except ValueError:  # leaf_mask fails when no pixel has enough colour
        return None, "I can't find a leaf in this photo."
    image = np.array(Image.open(path).convert("RGB").resize(damage.shape[::-1]))
    image[damage] = 0.4 * image[damage] + 0.6 * np.array([255, 0, 0])

    cnn_grade = predict(GRADE_CNN, path)
    rows = [
        ("Stress (CNN)", STRESSES[result["stress"]]),
        ("Damaged area (k-means)", f"{result['percent']:.1f}%"),
        ("Darkness compared with the leaf", f"{round(result['darkness'])} L*"),
        ("Spots", result["spots"]),
        ("**Grade (fuzzy)**", f"**{result['grade']} ({GRADES[result['grade']]})**"),
        ("Reason", result["reason"]),
        ("Grade of the CNN alone", f"{cnn_grade} ({GRADES[cnn_grade]})"),
    ]
    if result["near"]:
        rows.insert(5, ("Score", f"{result['score']:.2f}, near the boundary between two grades"))
    lines = [f"| {name} | {value} |" for name, value in rows]
    table = "\n".join([lines[0], "|---|---|"] + lines[1:])
    if damage.shape[0] > damage.shape[1]:
        table += "\n\nThe photos in the dataset are all horizontal, so please turn this one."
    return image, table

if __name__ == "__main__":
    leaves = load_leaves().set_index("id").loc[EXAMPLES]
    with gr.Blocks(title="Coffee leaf severity", analytics_enabled=False) as demo:
        gr.Markdown("# Coffee leaf severity\nUpload a photo of one leaf on a plain, light background, or choose a test leaf below.")
        photo = gr.Image(type="filepath", sources=["upload"], label="Photo", render=False)
        gr.Examples([str(p) for p in leaves["path"]], photo, label="Test leaves and their labels",
                    example_labels=[f"{i}: {STRESSES[row.stress]}, grade {row.severity}" for i, row in leaves.iterrows()])
        with gr.Row():
            photo.render()
            overlay = gr.Image(label="Damage in red", interactive=False, buttons=["fullscreen"])
        table = gr.Markdown()
        photo.change(show, photo, [overlay, table])
    demo.launch()