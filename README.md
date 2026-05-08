# Traffic Sign Detection

## Install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Verify dependencies
python -c "import streamlit, cv2, gtts, ultralytics; print('Dependencies OK')"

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

## Run Streamlit app
source .venv/bin/activate
streamlit run src/app.py

## Notes
- `cv2` is provided by the `opencv-python` package.
- `gTTS` is imported in code as `from gtts import gTTS`.
- If your IDE still shows missing imports, select the interpreter from `.venv/bin/python`.
