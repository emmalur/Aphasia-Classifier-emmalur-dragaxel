from datasets import load_dataset, load_metric

# Load dataset

data = {
    "Train": "Data/training.csv",
    "Test": "Data/test.csv"
}

dataset = load_dataset("csv", data_files=data_files, delimiter="\t", )
train_dataset = dataset["Train"]
eval_dataset = dataset["Test"]

print(train_dataset)
print(eval_dataset)