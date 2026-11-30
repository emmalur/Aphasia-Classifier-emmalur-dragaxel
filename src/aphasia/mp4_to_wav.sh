#!/bin/bash

for f in *.mp4; 
do 
    ffmpeg -i "$f" -vn -acodec pcm_s16le -ar 16000 -ac 1 "${f%.mp4}.wav"; 
done