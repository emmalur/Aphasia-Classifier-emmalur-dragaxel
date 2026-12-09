from datasets import load_dataset, Value
from transformers import pipeline
from evaluate import evaluator

import numpy as np
import torch

import os

#### Load Dataset ####

data = {
    "test": "../../Test Data/test.csv"
}

dataset = load_dataset("csv", data_files=data, delimiter="\t")

# Turn into string
dataset = dataset.cast_column("audio", Value("string"))

# Show first entry
dataset["test"][0]

# Make it into a ClassLabel
dataset = dataset.class_encode_column("label")

# Don't need speaker_id for rest
dataset = dataset.remove_columns(["speaker"])

labels = dataset["test"].features["label"].names
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = str(i)
    id2label[str(i)] = label

#### Set up Evaluation Function ####

# Because evaluator doesn't work with transformer 5
import transformers
if not hasattr(transformers, "TFPreTrainedModel"):
    class TFPreTrainedModel: pass
    transformers.TFPreTrainedModel = TFPreTrainedModel

task_eval = evaluator("audio-classification")

#### Set up model ####

pipe = pipeline(task="audio-classification", model="../../best_model")
results = task_eval.compute(
    model_or_pipeline=pipe, 
    data=dataset["test"], 
    metric="f1",
    input_column="audio",
    label_column="label",
    label_mapping=label2id,
)
print(results)
