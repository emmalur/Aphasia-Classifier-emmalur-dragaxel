# Aphasia Classifier

Run ```uv sync``` to download all packages for this

## Setup

Run ```uv sync``` to download all packages needed

If any of the data is mp4 use ```mp4_to_wav.sh``` to convert (needs ffmpeg)

Make sure data is seperated into Data/aphasia and Data/control.

Then run:
```uv run split_wav.py```
To make the long wav files into smaller wavs that are just one line of dialogue long

Finally run:
```uv run process.py```
To make csv files that Hugging Face datasets can load and to also split the data


## Training

Run:
```uv run model.py```
To train the model

The training isn't currently connected to any dashboard like tensorboard