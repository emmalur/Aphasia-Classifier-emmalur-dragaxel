import numpy as np
import pandas as pd

from pathlib import Path

import librosa
from sklearn.model_selection import StratifiedGroupKFold

data = []
speakers_aphasia = set()
## Add all data of PWA ##
for path in Path("../../Data/aphasia").glob("**/*.wav"):
    name = path.stem
    label = "aphasia"
    # Speaker should be folder name
    speaker = str(path).split("/")[-2]
    corpus = str(path).split("/")[-4]

    # Need to get rid of duplicate speaker folders for id (i.e. 1003-1, 1003-2, etc. should be all 1003)
    speaker_id = speaker.split("-")[0]
    speakers_aphasia.add(speaker_id)

    data.append({
        "name": name,
        "audio": path,
        "label": label,
        "speaker": f"{corpus}+{speaker_id}",
        "corpus": corpus,
    })

speakers_control = set()
for path in Path("../../Data/control").glob("**/*.wav"):
    name = path.stem
    label = "control"
    speaker = str(path).split("/")[-2]
    corpus = str(path).split("/")[-4]

    # Need to get rid of duplicate speaker folders for id (i.e. 1003-1, 1003-2, etc. should be all 1003)
    speaker_id = speaker.split("-")[0]
    speakers_control.add(speaker_id)

    data.append({
        "name": name,
        "audio": path,
        "label": label,
        "speaker": f"{corpus}+{speaker_id}",
        "corpus": corpus
    })

df = pd.DataFrame(data)

print("First 5 columns:")
print(df.head())

print(f"Number of PWA: {len(speakers_aphasia)}")
print(f"Number of control: {len(speakers_control)}")
print(f"Total: {len(speakers_aphasia) + len(speakers_control)}")

# Need to use so that speakers aren't split across training and test datasets
# 5 splits makes it easy to get 80% training and 20% test
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, df["label"], groups=df["speaker"])):
    # Sample shuffles the data
    train_df = df.iloc[train_idx].sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = df.iloc[val_idx].sample(frac=1, random_state=42).reset_index(drop=True)

train_df.to_csv("../../Data/train.csv", sep="\t", encoding="utf-8", index=False)
test_df.to_csv("../../Data/test.csv", sep="\t", encoding="utf-8", index=False)

# Show the percentage of each label in both datasets
print("Training Data label split:")
print(train_df["label"].value_counts(normalize=True) * 100)
print()
print("Test Data label split:")
print(test_df["label"].value_counts(normalize=True) * 100)

print("Dataset shapes:")
print(train_df.shape)
print(test_df.shape)