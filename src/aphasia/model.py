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

print("About to load dataset...")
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

# Sampling rate times the number of seconds the training data should be
MAX_LEN = 16000 * 1

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    arrays = []
    for x in examples["audio"]:
        a = x["array"]
        a = a[:MAX_LEN]

        # If you want to randomly jump to a section of the audio if it's too long
        # if len(a) > MAX_LEN:
        #     start = np.random.randint(0, len(a) - MAX_LEN + 1)
        #     a = a[start:start + MAX_LEN]

        arrays.append(a)
    inputs = feature_extractor(
        arrays, sampling_rate=feature_extractor.sampling_rate, max_length=MAX_LEN, truncation=True
    )
    return inputs

print("Extracting features from training data...")
train_ds = dataset["train"].map(preprocess_function, remove_columns="audio", batched=True)

def val_transform(examples):
    arrays = [x["array"][:MAX_LEN] for x in examples["audio"]]
    return feature_extractor(arrays, sampling_rate=16000, max_length=MAX_LEN, truncation=True)

val_ds = dataset["test"].map(val_transform, batched=True)

#### Set up Evaluation Function ####

f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    ref = eval_pred.label_ids
    
    return f1_metric.compute(predictions=predictions, references=ref)

#### Set up model ####

num_labels = len(id2label)
model = AutoModelForAudioClassification.from_pretrained(
    "facebook/wav2vec2-base", num_labels=num_labels, label2id=label2id, id2label=id2label
)

#### Training ####

# Change directory for each time you change hyperparameters
os.environ["TENSORBOARD_LOGGING_DIR"] = "../../logs/"

training_args = TrainingArguments(
    output_dir="../../runs/",
    eval_strategy="epoch",
    save_strategy="epoch",

    # Hyperparameters
    learning_rate=3e-5,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=32,
    num_train_epochs=10,
    warmup_steps=0.1,

    # Logging and Tensorboard
    logging_steps=10,
    report_to="tensorboard",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    bf16=True,
    # push_to_hub=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=feature_extractor,
    compute_metrics=compute_metrics,
)

print("Training model...")
trainer.train()