from datasets import load_dataset, Value
from transformers import pipeline, AutoModelForAudioClassification
from evaluate import evaluator

import numpy as np
import torch
import librosa

from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm
import os

#### Load Dataset ####

data = {
    "test": "../../Test Data/test.csv"
}

# Name of the directory where the model is stored in the Models directory
MODEL = "5sec_model"

dataset = load_dataset("csv", data_files=data, delimiter="\t")

# Turn into string
dataset = dataset.cast_column("audio", Value("string"))

# Make it into a ClassLabel
dataset = dataset.class_encode_column("label")

# Don't need speaker_id for rest
dataset = dataset.remove_columns(["speaker"])
dataset = dataset.shuffle(seed=42)

labels = dataset["test"].features["label"].names
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = i
    id2label[i] = label

#### Set up model ####

pipe = pipeline(task="audio-classification", model=f"../../Models/{MODEL}")

# How big should the input be for final test; None = whole file, or e.g. 16000 * 10 for 10 seconds
MAX_SAMPLES = None

print("Prediciting labels...")
preds, refs = [], dataset["test"]["label"]
for path in tqdm(dataset["test"]["audio"], total=len(dataset)):
    wav, _ = librosa.load(path, sr=16000, mono=True)
    wav = wav[:MAX_SAMPLES]
    out = pipe(wav, top_k=1)[0]["label"]
    preds.append(pipe.model.config.label2id[out])

preds = [int(p) for p in preds]

print("Scores on eval set:")
print('Accuracy:', round(accuracy_score(refs, preds), 3))
print('F1 score:', round(f1_score(refs, preds), 3))
print(classification_report(refs, preds, target_names=["aphasia", "control"]))
