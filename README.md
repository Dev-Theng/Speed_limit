# Traffic Sign Detection

## Install
pip install -r requirements.txt

## Convert Dataset
python src/convert_to_yolo.py

## Train
python src/train.py

## Detect Image
python src/detect_image.py

## Detect Video
python src/detect_video.py --camera-index 0

MacBook webcam only (avoid iPhone/Continuity Camera): keep `--camera-index 0` (try `1` if your built-in camera is not index 0).

## Webcam Voice Demo
python src/webcam_voice_demo.py --camera-index 0

run test 

streamlit run "d:\Speed Limit\src\app.py"

source "/Users/macairm2/Documents/The SIS/Speed Limit/.venv/bin/activate"
streamlit run "/Users/macairm2/Documents/The SIS/Speed Limit/src/app.py"
