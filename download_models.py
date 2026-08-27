"""Download the ONNX assets expected by chest.ocr_paddle."""

from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download


REPOSITORY = "monkt/paddleocr-onnx"
MODEL_FILES = {
    "detection/v5/det.onnx": "det.onnx",
    "languages/eslav/rec.onnx": "rec.onnx",
    "languages/eslav/dict.txt": "dict.txt",
    "preprocessing/textline-orientation/PP-LCNet_x1_0_textline_ori.onnx": "textline_ori.onnx",
    "preprocessing/doc-orientation/PP-LCNet_x1_0_doc_ori.onnx": "doc_ori.onnx",
}


def main() -> None:
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(exist_ok=True)

    for remote_path, local_name in MODEL_FILES.items():
        downloaded = hf_hub_download(repo_id=REPOSITORY, filename=remote_path)
        destination = models_dir / local_name
        copyfile(downloaded, destination)
        print(f"ready: {destination.name}")


if __name__ == "__main__":
    main()
