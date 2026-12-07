from datasets import load_dataset, Audio, Value
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, TrainingArguments, Trainer
import evaluate

import numpy as np
import torch

import os

#### Load Dataset ####

data = {
    "train": "../../Data/train.csv",
    "test": "../../Data/test.csv"
}

dataset = load_dataset("csv", data_files=data, delimiter="\t")

# Instead of storing the nparray in the tsv make it here
dataset = dataset.cast_column("audio", Value("string"))
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# Show first entry in both
dataset["train"][0]
dataset["test"][0]

# Make it into a ClassLabel
dataset = dataset.class_encode_column("label")

# Don't need speaker_id for rest
dataset.remove_columns(["speaker"])

labels = dataset["train"].features["label"].names
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = str(i)
    id2label[str(i)] = label

#### Extract Features ####

feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    inputs = feature_extractor(
        audio_arrays, sampling_rate=feature_extractor.sampling_rate, max_length=16000, truncation=True
    )
    return inputs

encoded_ds = dataset.map(preprocess_function, remove_columns="audio", batched=True)

#### Set up Evaluation Function ####

#accuracy = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return f1_metric.compute(predictions=predictions, references=eval_pred.label_ids)

#### Set up model ####

# # Could maybe use later
# model_name = "facebook/wav2vec2-large-960h-lv60-self"

num_labels = len(id2label)
model = AutoModelForAudioClassification.from_pretrained(
    "facebook/wav2vec2-base", num_labels=num_labels, label2id=label2id, id2label=id2label
)

#### Training ####

os.environ["TENSORBOARD_LOGGING_DIR"] = "../../logs"

training_args = TrainingArguments(
    output_dir="../../runs",
    eval_strategy="epoch",
    save_strategy="epoch",

    # Should figure out and change these values
    learning_rate=3e-5,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=32,

    # Logging and Tensorboard
    logging_steps=10,
    report_to="tensorboard",

    num_train_epochs=10,
    warmup_steps=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    # push_to_hub=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_ds["train"],
    eval_dataset=encoded_ds["test"],
    processing_class=feature_extractor,
    compute_metrics=compute_metrics,
)

trainer.train()