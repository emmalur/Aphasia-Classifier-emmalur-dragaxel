from datasets import load_dataset, load_metric
from transformers import AutoConfig, Wav2Vec2Processor

#### Load Dataset ####

data = {
    "train": "Data/training.csv",
    "test": "Data/test.csv"
}

dataset = load_dataset("csv", data_files=data_files, delimiter="\t", )
train_dataset = dataset["Train"]
eval_dataset = dataset["Test"]

print(train_dataset)
print(eval_dataset)

# We need to specify the input and output column
input_column = "path"
output_column = "label"

label_list = train_dataset.unique(output_column)
label_list.sort()
num_labels = len(label_list)

#### Set up model ####

model_name = "facebook/wav2vec2-large-960h-lv60-self"
# Could maybe switch to sum
pooling_mode = "mean"

config = AutoConfig.from_pretrained(
    model_name_or_path,
    num_labels=num_labels,
    label2id={label: i for i, label in enumerate(label_list)},
    id2label={i: label for i, label in enumerate(label_list)},
    finetuning_task="wav2vec2_clf",
)
setattr(config, 'pooling_mode', pooling_mode)