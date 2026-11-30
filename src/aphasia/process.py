import numpy as np
import pandas as pd

from pathlib import Path

import librosa
from sklearn.model_selection import train_test_split

data = []
## Add all data of PWA ##
for path in Path("../../Data/aphasia").glob("**/*.wav"):
    name = path.stem
    label = "aphasia"

    try:
        audio_array, sample_rate = librosa.load(path, sr=16000, mono=True)

        data.append({
            "name": name,
            "audio": {
                "array": audio_array,
                "path": path,
                "sampling_rate": sample_rate
            },
            "label": label
        })

    except Exception as e:
        # Make sure we have no broken audio files
        print(str(path), e)

for path in Path("../../Data/control").glob("**/*.wav"):
    name = path.stem
    label = "control"

    try:
        audio_array, sample_rate = librosa.load(path, sr=16000, mono=True)

        data.append({
            "name": name,
            "audio": {
                "array": audio_array,
                "path": path,
                "sampling_rate": sample_rate
            },
            "label": label
        })

    except Exception as e:
        # Make sure we have no broken audio files
        print(str(path), e)

df = pd.DataFrame(data)
# Show first 5 columns
print(df.head())

# Need to make it so individuals aren't split across datasets
# Automatically shuffles but keeps the porportions of control vs aphasia labeled data the same in both datasets
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_df.to_csv("../../Data/train.csv", sep="\t", encoding="utf-8", index=False)
test_df.to_csv("../../Data/test.csv", sep="\t", encoding="utf-8", index=False)

print(train_df.shape)
print(test_df.shape)