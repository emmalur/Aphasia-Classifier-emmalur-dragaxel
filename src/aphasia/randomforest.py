import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

import pandas as pd
import numpy as np

from tqdm import tqdm

from pathlib import Path

SECONDS = 1

# Where the Training and Testing MFCCs data should be outputed
TRAINING = "../../Data/mfcc_train_10sec.csv"
TESTING = "../../Test Data/mfcc_test.csv"
# Still need to go down and change where the input comes from 


feat_cols = [f"f{i}" for i in range(40)]   # 20 means + 20 stds
cols = feat_cols + ["label"]

def clip_features(clip, sr):
    mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=20)   # (20, frames)
    # The mean and standard deviation of every mfcc 
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])  # (40,)

if not Path(TRAINING).is_file():
    print("Couldn't find mfcc_train.csv")
    train_df = pd.read_csv("../../Data/train_10sec.csv", delimiter='\t')

    train_data = []
    print(f"Getting features of training data clips...")
    for row in tqdm(train_df.itertuples(), total=len(train_df)):
        y, sr = librosa.load(row.audio, sr=16000, mono=True)
        clip_len = sr * SECONDS  # 1 second = sampling rate * 1

        for i, start in enumerate(range(0, len(y), clip_len)):
            clip = y[start : start + clip_len]
            if len(clip) == clip_len:  # drop trailing partial clip (or pad with librosa.util.fix_length)
                feats = clip_features(clip, sr)
                train_data.append([*feats, row.label])

    mfcc_train_df = pd.DataFrame(train_data, columns=cols)
    print("Writing out training features...")
    mfcc_train_df.to_csv(TRAINING, sep="\t", encoding="utf-8", index=False)
else:
    print("Found mfcc_train.csv")
    mfcc_train_df = pd.read_csv(TRAINING, delimiter='\t')

print()

if not Path(TESTING).is_file():
    print("Couldn't find mfcc_test.csv")
    val_df = pd.read_csv("../../Test Data/test.csv", delimiter='\t')

    print(f"Getting features for evaluation data clips...")
    val_data = []
    for row in tqdm(val_df.itertuples(), total=len(val_df)):
        y, sr = librosa.load(row.audio, sr=16000, mono=True)

        clip_len = sr * SECONDS  # 1 second = sr samples

        for i, start in enumerate(range(0, len(y), clip_len)):
            clip = y[start : start + clip_len]
            if len(clip) == clip_len:  # drop trailing partial clip (or pad with librosa.util.fix_length)
                feats = clip_features(clip, sr)
                val_data.append([*feats, row.label])

    mfcc_eval_df = pd.DataFrame(val_data, columns=cols)
    print("Writing out evaluation features...")
    mfcc_eval_df.to_csv(TESTING, sep="\t", encoding="utf-8", index=False)
else:
    print("Found mfcc_test.csv")
    mfcc_eval_df = pd.read_csv(TESTING, delimiter='\t')

print()

# Between 40 and 60 estimators (trees)
model = RandomForestClassifier(n_estimators=60, max_depth=None, random_state=0)

X_train = mfcc_train_df.drop(columns="label")
y_train = mfcc_train_df["label"]
X_test  = mfcc_eval_df.drop(columns="label")
y_test  = mfcc_eval_df["label"]

print("Training Random Forest Classifier...")
model.fit(X_train, y_train)

print("Model predicting on eval set...")
preds = model.predict(X_test)
print("Scores on eval set:")
print('Accuracy:', round(accuracy_score(y_test, preds), 3))
print('F1 score:', round(f1_score(y_test, preds, pos_label="aphasia"), 3))
print(classification_report(y_test, preds, target_names=["aphasia", "control"]))
