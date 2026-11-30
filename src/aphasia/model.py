from datasets import load_dataset, Audio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, TrainingArguments, Trainer
import evaluate

import numpy as np

#### Load Dataset ####

data = {
    "train": "../../Data/train.csv",
    "test": "../../Data/test.csv"
}

dataset = load_dataset("csv", data_files=data, delimiter="\t")

print(dataset["train"][0])
print(dataset["test"][0])

# Make it into a ClassLabel
dataset = dataset.class_encode_column("label")

labels = dataset["train"].features["label"].names
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = str(i)
    id2label[str(i)] = label

#### Extract Features ####

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    inputs = feature_extractor(
        audio_arrays, sampling_rate=feature_extractor.sampling_rate, max_length=16000, truncation=True
    )
    return inputs

encoded_ds = dataset.map(preprocess_function, remove_columns="audio", batched=True)

#### Set up Evaluation Function ####

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=eval_pred.label_ids)

#### Set up model ####

model_name = "facebook/wav2vec2-large-960h-lv60-self"
