"""Trains a CNN to predict the stress or the severity grade, with the same setup as Esgario et al. (2020)"""
import argparse
import json
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from src.data import DATA, GRADES, STRESSES, load_leaves

ROOT = DATA.parent
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Same augmentation as the authors
AUGMENT = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomApply([transforms.RandomRotation(10)], p=0.25),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
    transforms.ToTensor(),
    NORMALIZE,
])
PLAIN = transforms.Compose([transforms.ToTensor(), NORMALIZE])

class LeafDataset(Dataset):
    def __init__(self, leaves, target, augment=False):
        # Resize every photo once here, which is faster than reading the JPEGs every epoch
        self.images = [Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR) for p in leaves["path"]]
        self.labels = leaves[target].tolist()
        self.transform = AUGMENT if augment else PLAIN

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]

def balanced_sampler(labels):
    # Weight by 1 / class size so every class is sampled equally, like the authors
    counts = np.bincount(labels, minlength=5)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(labels))

def small_cnn():
    layers = []
    for c_in, c_out in [(3, 32), (32, 64), (64, 128), (128, 256)]:
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 5))

def build_model(kind):
    """kind is pretrained (ResNet-50 on ImageNet), scratch (ResNet-50, random weights) or small"""
    if kind == "small":
        return small_cnn()
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if kind == "pretrained" else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 5)
    return model

def run_epoch(model, loader, loss_fn, optimizer=None):
    """One pass over the data, trains when an optimizer is given"""
    model.train(optimizer is not None)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds += out.argmax(1).tolist()
            labels += y.tolist()
    return total_loss / len(labels), np.array(preds), np.array(labels)

def scores(labels, preds, ordinal=False):
    """Accuracy, macro precision, recall and F1, plus within-one accuracy for grades"""
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    result = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": confusion_matrix(labels, preds, labels=range(5)).tolist(),
    }
    if ordinal:
        result["within_one"] = float(np.mean(np.abs(labels - preds) <= 1))
    return result

def save_confusion(matrix, names, path):
    fig = Figure(figsize=(5.5, 4.5))
    ax = fig.subplots()
    ConfusionMatrixDisplay(np.array(matrix), display_labels=names).plot(ax=ax, colorbar=False, xticks_rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["stress", "severity"], required=True)
    parser.add_argument("--model", choices=["pretrained", "scratch", "small"], default="pretrained")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    name = f"cnn_{args.target}_{args.model}"
    torch.manual_seed(0)

    leaves = load_leaves()
    train = LeafDataset(leaves[leaves["split"] == "train"], args.target, augment=True)
    train_loader = DataLoader(train, batch_size=32, sampler=balanced_sampler(train.labels))
    val_loader = DataLoader(LeafDataset(leaves[leaves["split"] == "val"], args.target), batch_size=64)
    test_loader = DataLoader(LeafDataset(leaves[leaves["split"] == "test"], args.target), batch_size=64)

    model = build_model(args.model).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    # Hyperparameters from Table 3 of the paper, every 20 epochs lr is multiplied by 1/2 and 1/5 in alternation
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: [1, 0.5, 0.1, 0.05, 0.01][min(e // 20, 4)])

    checkpoint = ROOT / "checkpoints" / f"{name}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    history, best_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, preds, labels = run_epoch(model, val_loader, loss_fn)
        schedule.step()
        val_acc = float(np.mean(preds == labels))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc})
        print(f"epoch {epoch:3d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  val acc {val_acc:.3f}", flush=True)
        # Keep the weights with the lowest val loss, like the paper
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    _, preds, labels = run_epoch(model, test_loader, loss_fn)
    test = scores(labels, preds, ordinal=args.target == "severity")
    print(f"best epoch {best_epoch}, test accuracy {test['accuracy']:.4f} ({int(np.sum(preds == labels))}/{len(labels)}), macro F1 {test['f1']:.4f}")

    results = {"target": args.target, "model": args.model, "best_epoch": best_epoch, "test": test, "history": history}
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(results, indent=2))
    save_confusion(test["confusion"], STRESSES if args.target == "stress" else GRADES, ROOT / "results" / f"{name}_confusion.png")

if __name__ == "__main__":
    main()