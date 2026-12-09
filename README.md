# Coffee leaf severity grading

This is my COMP 3106 (Fall 2026) project. I'm trying to grade how badly a coffee leaf is damaged by pests or disease, from a single photo of the leaf.

The dataset labels each leaf with its main problem (such as leaf miner, rust, brown leaf spot, cercospora, or healthy) and a severity grade from 0 to 4. Most work on this data trains one CNN to predict the grade directly. I wanted something that can also explain the grade it gives, so the system has three steps:

1. A CNN pretrained on ImageNet is fine-tuned to tell which problem the leaf has.
2. I measure how much of the leaf is damaged by clustering its pixel colours with k-means in CIELAB. This step works without any pixel labels.
3. A small Mamdani fuzzy system takes that percentage, along with how dark the damage is and how many spots there are, and turns it into a grade. It also gives a short reason for each grade and flags leaves that are close to the boundary between two grades.

To evaluate it, I compare it with a CNN that predicts the grade directly. I trained that CNN the same way as Esgario et al. (2020), and it gets 84.13% on the test set, which matches their single-task ResNet-50. Their multi-task ResNet-50 gets 86.51%, and the highest result in their paper is 86.9%, from a multi-task AlexNet.

On the same 252 test leaves, my system gets 77.78% (196/252), and 98.8% of its grades are at most one grade off. Fixed thresholds of 5, 10 and 15% on the same percentage also get 77.78%, so the fuzzy rules don't improve the accuracy. The flag marks 42 leaves as close to a boundary, and 28 of the 56 wrong grades are on these leaves. I looked at six of the largest errors: in four of them k-means misses pale rust, and in the other two it counts yellow tissue and veins as damage.

I check the damage percentage against the hand-drawn masks. I chose the k-means settings on 425 masks and tested on the other 75, which belong to the test set. I tested twice. With my first version, the mean absolute error was 1.41 percentage points, and the mean IoU was 0.614 on the 62 leaves that have damage. On the 425 masks I saw that it counted brown shadows as damage and missed small spots, so I changed how it finds the leaf and how k-means chooses its first centres. With the new version, the error is 0.84 points and the IoU is 0.731.

## Set up

I used Python 3.11.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Data

The images come from BRACOL (Krohling, Esgario and Ventura, 2019). I got them from the authors' repo, [esgario/lara2018](https://github.com/esgario/lara2018), and use two folders from it with the same layout:

    data/
      classification/   leaf/ (the photos) and dataset.csv (the labels)
      segmentation/     images/ and annotations/ (500 leaves with masks)

Like the authors, I use the 1,685 leaves listed in `dataset.csv` (the folder has 1,747 photos in total). The masks are black for background, green for leaf and red for damage. I use them to check my damage percentages.

The data isn't in this repo because it's too big.

## How to run

The trained CNNs aren't in the repo because they are too big, so train both first. Each one takes about 25 minutes on my Mac:

    python -m src.cnn --target stress
    python -m src.cnn --target severity

Then run the other steps:

    python -m src.segment     # compares k-means with the 425 masks
    python -m src.fuzzy       # compares the fuzzy rules with fixed thresholds on the validation leaves
    python -m src.pipeline    # grades the validation leaves with all three steps

`src.segment` and `src.pipeline` give the test results with `--test`. The scores can differ a little from mine after training again, because the results on a GPU vary between runs.

To grade one photo, give its path:

    python -m src.pipeline data/classification/leaf/49.jpg

The notebooks make the figures of the data and of the segmentation in `results/`.