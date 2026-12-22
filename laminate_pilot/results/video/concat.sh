#!/bin/bash
# joins the scene files in order into neural_operator_story.mp4
cd "$(dirname "$0")"
FF=$(python -P -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
rm -f list.txt; for s in intro train_V1 train_V2 flow sweep lock outro; do echo "file 'scene_$s.mp4'" >> list.txt; done
"$FF" -y -loglevel error -f concat -safe 0 -i list.txt -c copy neural_operator_story.mp4 && rm list.txt
