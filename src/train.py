from ultralytics import YOLO
import shutil
from pathlib import Path
import torch

def main() -> None:
    # Select GPU when available (CUDA > MPS > CPU)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print("Using device:", device)

    # Load YOLOv11 nano model
    model = YOLO("models/yolov11n.pt")  # n

    # TRAIN (IMPORTANT: correct data.yaml path)
    results = model.train(
        data="data/data.yaml",
        epochs=100,
        imgsz=640,
        batch=4,
        device=device,
        project="runs/detect",
        name="yolov11n",
        workers=0,  # avoid Windows multiprocessing bootstrap error
    )

    # Zip the run folder for easy download after training
    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else Path("runs/detect/yolov11n")
    zip_path = save_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(save_dir), "zip", root_dir=str(save_dir))
    print(f"Zipped results: {zip_path}")


if __name__ == "__main__":
    main()
