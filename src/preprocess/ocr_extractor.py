from __future__ import annotations

from pathlib import Path
from typing import Dict, List

class OCRExtractor:
    def __init__(
        self,
        det_model_dir: str | Path,
        rec_model_dir: str | Path,
        cls_model_dir: str | Path,
        language: str,
        use_gpu: bool = True,
        drop_score: float = 0.5,
        max_text_len: int = 200,
    ):
        from paddleocr import PaddleOCR

        self.drop_score = drop_score
        self.max_text_len = max_text_len
        lang = "ch" if language == "zh" else "en"

        self.ocr = PaddleOCR(
            det_model_dir=str(det_model_dir),
            rec_model_dir=str(rec_model_dir),
            cls_model_dir=str(cls_model_dir),
            use_angle_cls=True,
            lang=lang,
            use_gpu=use_gpu,
            show_log=False,
        )

    def extract(self, image_path: str | Path) -> List[Dict]:
        try:
            result = self.ocr.ocr(str(image_path), cls=True)
        except Exception as exc:
            raise RuntimeError(f"OCR inference failed: {image_path}") from exc

        if not result or result[0] is None:
            return []

        blocks: List[Dict] = []
        for line in result[0]:
            try:
                points, (text, score) = line[0], line[1]
            except (ValueError, TypeError, IndexError):
                continue
            if score is None or score < self.drop_score:
                continue
            text = (text or "").strip()
            if not text:
                continue
            text = text[: self.max_text_len]
            box = [[float(p[0]), float(p[1])] for p in points]
            blocks.append({"text": text, "score": float(score), "box": box})
        return blocks

    def concat_text(self, blocks: List[Dict]) -> str:
        return " ".join(b["text"] for b in blocks).strip()
