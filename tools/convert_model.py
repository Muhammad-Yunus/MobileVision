#!/usr/bin/env python3
"""
Mobile Vision — Model Conversion, Pruning & Quantization Studio CLI
===================================================================
Mengonversi model PyTorch/Ultralytics (.pt) atau ONNX (.onnx) ke format
LiteRT (.tflite GPU FP16 / NPU INT8 / XNNPACK SIMD) atau ONNX Mobile (.onnx INT8 / FP16)
dengan Structured/Unstructured Pruning, BatchNorm recalibration, optional fine-tuning,
auto-download COCO128 calibration dataset saat dibutuhkan, verifikasi deteksi pasca-ekspor,
dan otomatis membuat companion <model>.json (ModelManifest) + <model>.txt (labels).

Contoh pakai:
  # 1. LiteRT GPU FP16 lossless (Rekomendasi FPS & akurasi tertinggi untuk yolo11n)
  python tools/convert_model.py --input yolo11n.pt --target litert_gpu_fp16 --imgsz 416

  # 2. LiteRT NPU Full-INT8 + auto-download COCO128 calibration images
  python tools/convert_model.py --input yolo11n.pt --target litert_npu_int8 --imgsz 416 --auto-coco-calib

  # 3. Pruning + Fine-Tuning otomatis memakai COCO128
  python tools/convert_model.py --input yolo11n.pt --target litert_npu_int8 --imgsz 416 --prune 0.15 --finetune-epochs 3 --auto-coco-calib

  # 4. ONNX Static QDQ INT8 + auto-download COCO128 calibration
  python tools/convert_model.py --input yolo11n.onnx --target onnx_int8 --imgsz 416 --auto-coco-calib
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple


MV_CONVERTER_VERSION = 6


DEFAULT_COCO_80_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert, prune, and quantize .pt / .onnx vision models for Mobile Vision (LiteRT 2.3 & ORT)."
    )
    parser.add_argument("--input", required=True, help="Path ke file .pt (Ultralytics) atau .onnx")
    parser.add_argument(
        "--target",
        required=True,
        choices=[
            "litert_gpu_fp16",
            "litert_npu_int8",
            "litert_cpu_xnnpack",
            "onnx_int8",
            "onnx_fp16",
        ],
        help="Target akselerator & presisi mobile.",
    )
    parser.add_argument("--imgsz", type=int, default=416, help="Ukuran input persegi model (mis. 320, 416, 640).")
    parser.add_argument(
        "--int8-mode",
        choices=["auto", "full_int8", "float_io"],
        default="auto",
        help="Untuk target litert_npu_int8 (.pt): 'full_int8' (INT8 I/O untuk NPU), 'float_io' (FP32 I/O + INT8 internal), atau 'auto' (uji full_int8 lalu fallback aman ke float_io bila skor turun).",
    )
    parser.add_argument(
        "--prune",
        type=float,
        default=0.0,
        help="Rasio pruning bobot Conv2d pada .pt (0.0 - 0.60). Untuk model Nano (yolo11n), gunakan 0.0 kecuali disertai --finetune-epochs > 0.",
    )
    parser.add_argument(
        "--prune-method",
        choices=["structured", "unstructured"],
        default="structured",
        help="Metode pruning PyTorch: 'structured' (filter L2 channel) atau 'unstructured' (global L1).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=0,
        help="Jumlah epoch fine-tuning setelah pruning untuk memulihkan akurasi (membutuhkan --data atau --auto-coco-calib).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-4,
        help="Learning rate awal saat fine-tuning pasca-pruning.",
    )
    parser.add_argument("--data", default=None, help="Path dataset .yaml Ultralytics untuk kalibrasi INT8 / fine-tune.")
    parser.add_argument("--calib-dir", default=None, help="Folder berisi foto .jpg/.png untuk kalibrasi INT8 & BN recalibration.")
    parser.add_argument("--calib-samples", type=int, default=64, help="Jumlah maksimum gambar kalibrasi.")
    parser.add_argument(
        "--auto-coco-calib",
        action="store_true",
        help="Otomatis unduh dataset kalibrasi COCO128 (fallback COCO8) bila --calib-dir / --data belum diset dan target butuh INT8 atau pruning.",
    )
    parser.add_argument(
        "--task",
        choices=["auto", "object_detection", "pose_estimation", "classification", "face_recognition"],
        default="auto",
        help="Task manifest output.",
    )
    parser.add_argument("--labels", default=None, help="Path opsional file .txt daftar label (1 kelas per baris).")
    parser.add_argument("--output-dir", default="./converted_models", help="Folder output hasil konversi.")
    parser.add_argument("--name", default=None, help="Nama dasar output file (tanpa ekstensi).")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Lewati sanity check inferensi pasca-ekspor.",
    )
    return parser.parse_args()


def load_labels(labels_path: Optional[str], model_names: Optional[Dict[int, str]] = None) -> List[str]:
    if labels_path and os.path.isfile(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        if lines:
            return lines
    if model_names:
        return [str(model_names[k]) for k in sorted(model_names.keys())]
    return DEFAULT_COCO_80_LABELS


def collect_calibration_images(calib_dir: Optional[str], limit: int) -> List[str]:
    if not calib_dir or not os.path.isdir(calib_dir):
        return []
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
    images: List[str] = []
    for pat in patterns:
        images.extend(glob.glob(os.path.join(calib_dir, "**", pat), recursive=True))
    filtered = [
        p for p in images
        if "__MACOSX" not in Path(p).parts and not Path(p).name.startswith("._")
    ]
    filtered.sort()
    return filtered[: max(1, limit)]


def find_builtin_sample_images() -> List[str]:
    """Cari gambar contoh bawaan paket ultralytics (mis. bus.jpg / zidane.jpg) untuk sanity check."""
    found: List[str] = []
    try:
        import ultralytics

        assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
        if assets_dir.is_dir():
            for name in ("bus.jpg", "zidane.jpg"):
                candidate = assets_dir / name
                if candidate.is_file():
                    found.append(str(candidate))
    except Exception:
        pass
    return found


def ensure_coco_calibration_dataset(task: str = "object_detection") -> Tuple[Optional[str], Optional[str]]:
    """
    Mengunduh dataset COCO kalibrasi resmi secara otomatis lewat Ultralytics
    (`coco128.yaml` ~128 gambar, atau `coco8.yaml`, atau `coco8-pose.yaml` untuk pose)
    dan mengembalikan (images_dir, yaml_path).
    """
    candidates = ["coco8-pose.yaml", "coco128.yaml", "coco8.yaml"] if task == "pose_estimation" else ["coco128.yaml", "coco8.yaml"]
    try:
        from ultralytics.data.utils import check_det_dataset

        for yaml_name in candidates:
            try:
                print(f"[Calib] Mengunduh / memverifikasi dataset kalibrasi COCO ({yaml_name})...")
                info = check_det_dataset(yaml_name)
                val_path = info.get("val") or info.get("train")
                if isinstance(val_path, list) and val_path:
                    val_path = val_path[0]
                img_dir: Optional[Path] = Path(str(val_path)) if val_path else None
                if img_dir and not img_dir.is_dir():
                    root_path = Path(str(info.get("path", "")))
                    if (root_path / img_dir).is_dir():
                        img_dir = root_path / img_dir
                yaml_resolved = info.get("yaml_file") or yaml_name
                if img_dir and img_dir.is_dir():
                    print(f"[Calib] Dataset siap di: {img_dir} (yaml={yaml_resolved})")
                    return str(img_dir), str(yaml_resolved)
            except Exception as exc:
                print(f"[Calib] Gagal mengambil {yaml_name}: {exc}")
    except Exception as exc:
        print(f"[Calib] Ultralytics check_det_dataset tidak tersedia: {exc}")
    return None, None


def build_temp_calib_yaml(images: List[str], num_classes: int, temp_dir: str) -> str:
    """Membuat dataset YAML sementara untuk kalibrasi INT8 Ultralytics dari folder gambar mentah."""
    img_dir = Path(temp_dir) / "calib_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(images):
        dst = img_dir / f"calib_{idx:04d}{Path(src).suffix}"
        shutil.copy2(src, dst)

    yaml_path = Path(temp_dir) / "calib_data.yaml"
    yaml_content = (
        f"path: {Path(temp_dir).resolve().as_posix()}\n"
        f"train: calib_imgs\n"
        f"val: calib_imgs\n"
        f"nc: {max(1, num_classes)}\n"
        f"names: {json.dumps([f'c{i}' for i in range(max(1, num_classes))])}\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return str(yaml_path)


def apply_pytorch_pruning(
    torch_model,
    prune_ratio: float,
    method: str,
    calib_images: List[str],
    imgsz: int,
) -> Tuple[int, int]:
    """
    Menerapkan pruning terstruktur/unstructured pada backbone & neck Conv2d PyTorch
    tanpa merusak stem awal (model.0/model.1) dan head deteksi (Detect/Pose/Classify),
    lalu melakukan fuse mask & rekalibrasi statistik BatchNorm.
    """
    import torch
    import torch.nn as nn
    import torch.nn.utils.prune as prune

    if prune_ratio <= 0.0:
        return 0, 0

    clamped = min(max(prune_ratio, 0.0), 0.60)
    eligible_convs: List[Tuple[str, nn.Conv2d]] = []
    for name, module in torch_model.named_modules():
        if isinstance(module, nn.Conv2d):
            lower = name.lower()
            is_stem = lower.startswith("model.0.") or lower.startswith("model.1.")
            is_head = any(tok in lower for tok in ("dfl", "cv2", "cv3", ".m.22", ".23.", "detect", "pose", "proto", "linear"))
            if not is_stem and not is_head and module.out_channels >= 32 and module.weight.numel() >= 512:
                eligible_convs.append((name, module))

    if not eligible_convs:
        return 0, 0

    if method == "structured":
        for _, conv in eligible_convs:
            prune.ln_structured(conv, name="weight", amount=clamped, n=2, dim=0)
            prune.remove(conv, "weight")
    else:
        params = [(conv, "weight") for _, conv in eligible_convs]
        prune.global_unstructured(
            params,
            pruning_method=prune.L1Unstructured,
            amount=clamped,
        )
        for _, conv in eligible_convs:
            prune.remove(conv, "weight")

    total_weights = 0
    zero_weights = 0
    for _, conv in eligible_convs:
        w = conv.weight.detach()
        total_weights += w.numel()
        zero_weights += int((w == 0).sum().item())

    bn_images = calib_images[:24] if calib_images else find_builtin_sample_images()
    if bn_images:
        import numpy as np
        from PIL import Image

        torch_model.train()
        for m in torch_model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None

        try:
            model_device = next(torch_model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        with torch.no_grad():
            for img_path in bn_images:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB").resize((imgsz, imgsz))
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(model_device)
                    torch_model(tensor)

        torch_model.eval()
    else:
        print("[Warn] Tidak ada gambar kalibrasi untuk BatchNorm recalibration pasca-pruning.")

    return zero_weights, total_weights


def infer_task_and_decoder(task_arg: str, yolo_task: Optional[str]) -> Tuple[str, str]:
    resolved = task_arg
    if resolved == "auto":
        mapping = {
            "detect": "object_detection",
            "pose": "pose_estimation",
            "classify": "classification",
        }
        resolved = mapping.get(yolo_task or "detect", "object_detection")

    decoder_map = {
        "object_detection": "yolo_v8",
        "pose_estimation": "yolo_pose",
        "classification": "classification",
        "face_recognition": "face_embedding",
    }
    return resolved, decoder_map.get(resolved, "yolo_v8")


def write_manifest_and_labels(
    model_path: Path,
    task: str,
    decoder: str,
    precision: str,
    imgsz: int,
    layout: str,
    labels: List[str],
) -> Tuple[Path, Path]:
    manifest = {
        "name": model_path.name,
        "task": task,
        "precision": precision,
        "decoder": decoder,
        "inputWidth": imgsz,
        "inputHeight": imgsz,
        "layout": layout,
        "bgrOrder": False,
        "normalizeMean": [0.0, 0.0, 0.0],
        "normalizeStd": [255.0, 255.0, 255.0],
        "labels": labels,
    }
    json_path = model_path.with_suffix(".json")
    txt_path = model_path.with_suffix(".txt")
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    txt_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return json_path, txt_path


def _load_sample_rgb_letterbox(img_path: str, imgsz: int):
    import numpy as np
    from PIL import Image

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        src_w, src_h = rgb.size
        scale = min(imgsz / max(1, src_w), imgsz / max(1, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
        pad_x = (imgsz - new_w) // 2
        pad_y = (imgsz - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        return np.asarray(canvas, dtype=np.float32) / 255.0


def _summarize_output(
    output: "np.ndarray",
    task: str,
    labels: List[str],
    conf_thresh: float = 0.20,
) -> Tuple[float, List[Tuple[str, float]]]:
    import numpy as np

    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1 and task == "classification":
        logits = arr[0]
        exp_v = np.exp(logits - np.max(logits)) if (np.min(logits) < 0 or np.max(logits) > 1.0) else logits
        probs = exp_v / np.sum(exp_v) if (np.min(logits) < 0 or np.max(logits) > 1.0) else logits
        cid = int(np.argmax(probs))
        lbl = labels[cid] if cid < len(labels) else f"class_{cid}"
        return float(probs[cid]), [(lbl, float(probs[cid]))]

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        return 0.0, []

    if task == "pose_estimation":
        if arr.shape[0] == 56:
            confs = arr[4, :]
        elif arr.shape[1] == 56:
            confs = arr[:, 4]
        else:
            return 0.0, []
        max_p = float(np.max(confs)) if confs.size else 0.0
        hits = int(np.sum(confs >= conf_thresh))
        return max_p, [("person", max_p)] if hits > 0 else []

    if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
        scores_mat = arr[4:, :]
        class_ids = np.argmax(scores_mat, axis=0)
        raw_best = scores_mat[class_ids, np.arange(scores_mat.shape[1])]
    elif arr.shape[1] >= 5:
        scores_mat = arr[:, 4:]
        class_ids = np.argmax(scores_mat, axis=1)
        raw_best = scores_mat[np.arange(scores_mat.shape[0]), class_ids]
    else:
        return 0.0, []

    if raw_best.size == 0:
        return 0.0, []

    step = max(1, raw_best.size // 64)
    sample = raw_best[::step]
    if float(np.min(sample)) < -0.05 or float(np.max(sample)) > 1.05:
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_best, -20.0, 20.0)))
    else:
        probs = raw_best

    max_prob = float(np.max(probs))
    hits_idx = np.where(probs >= conf_thresh)[0]
    top_order = hits_idx[np.argsort(-probs[hits_idx])][:8]
    summary: List[Tuple[str, float]] = []
    for idx in top_order:
        cid = int(class_ids[idx])
        lbl = labels[cid] if 0 <= cid < len(labels) else f"class_{cid}"
        summary.append((lbl, float(probs[idx])))
    return max_prob, summary


def _is_nchw_shape(shape: List[int]) -> bool:
    return len(shape) == 4 and shape[1] in (1, 3) and shape[3] not in (1, 3)


def inspect_tflite_export(model_path: Path) -> Tuple[str, str, str]:
    """
    Inspeksi layout input ('NCHW' / 'NHWC'), tipe tensor I/O, dan presisi sebenarnya
    ('INT8' / 'FP16' / 'FP32') langsung dari file .tflite.
    """
    import numpy as np

    interp = None
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        interp = Interpreter(model_path=str(model_path))
    except Exception:
        try:
            import tensorflow as tf

            interp = tf.lite.Interpreter(model_path=str(model_path))
        except Exception:
            return "NHWC", "UNKNOWN", "FP32"

    try:
        interp.allocate_tensors()
        in_details = interp.get_input_details()
        if not in_details:
            return "NHWC", "UNKNOWN", "FP32"
        d0 = in_details[0]
        in_shape = [int(x) for x in d0["shape"]]
        layout = "NCHW" if _is_nchw_shape(in_shape) else "NHWC"
        in_dtype = d0["dtype"]
        io_type = (
            "INT8" if in_dtype == np.int8 else
            "UINT8" if in_dtype == np.uint8 else
            "FLOAT16" if in_dtype == np.float16 else
            "FLOAT32"
        )
        tensor_details = interp.get_tensor_details()
        has_int8 = in_dtype in (np.int8, np.uint8) or any(
            t.get("dtype") in (np.int8, np.uint8) for t in tensor_details
        )
        has_fp16 = in_dtype == np.float16 or any(
            t.get("dtype") == np.float16 for t in tensor_details
        )
        precision = "INT8" if has_int8 else ("FP16" if has_fp16 else "FP32")
        return layout, io_type, precision
    except Exception:
        return "NHWC", "UNKNOWN", "FP32"


def verify_exported_model(
    model_path: Path,
    task: str,
    imgsz: int,
    labels: List[str],
    sample_images: List[str],
    log_details: bool = True,
) -> float:
    """Inspeksi tensor input/output & jalankan uji inferensi pada gambar contoh. Mengembalikan max_conf."""
    import numpy as np

    builtin = find_builtin_sample_images()
    test_images = builtin or sample_images
    sample_img = test_images[0] if test_images else None
    max_prob = 0.0

    if model_path.suffix.lower() == ".tflite":
        interp = None
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

            interp = Interpreter(model_path=str(model_path))
        except Exception:
            try:
                import tensorflow as tf

                interp = tf.lite.Interpreter(model_path=str(model_path))
            except Exception as exc:
                if log_details:
                    print(f"[Verify] Skip inspeksi TFLite: {exc}")
                return -1.0

        try:
            interp.allocate_tensors()
            in_details = interp.get_input_details()
            out_details = interp.get_output_details()
            in_shape = [int(x) for x in in_details[0]["shape"]] if in_details else []
            is_nchw_input = _is_nchw_shape(in_shape)
            if log_details:
                print("[Verify LiteRT] Inputs :", [(d["name"], d["shape"].tolist(), str(d["dtype"]), d.get("quantization")) for d in in_details])
                print("[Verify LiteRT] Outputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"]), d.get("quantization")) for d in out_details])
                if in_details:
                    print(f"[Verify LiteRT] Layout terdeteksi: {'NCHW' if is_nchw_input else 'NHWC'}")

            if sample_img and in_details:
                d0 = in_details[0]
                eff_h = in_shape[2] if (is_nchw_input and len(in_shape) == 4 and in_shape[2] > 0) else (
                    in_shape[1] if (not is_nchw_input and len(in_shape) == 4 and in_shape[1] > 0) else imgsz
                )
                eff_w = in_shape[3] if (is_nchw_input and len(in_shape) == 4 and in_shape[3] > 0) else (
                    in_shape[2] if (not is_nchw_input and len(in_shape) == 4 and in_shape[2] > 0) else imgsz
                )
                eff_size = eff_h if eff_h == eff_w and eff_h > 0 else imgsz
                arr = _load_sample_rgb_letterbox(sample_img, eff_size)[None, ...]
                if is_nchw_input:
                    arr = np.transpose(arr, (0, 3, 1, 2))
                arr = np.ascontiguousarray(arr)
                dtype = d0["dtype"]
                if dtype in (np.int8, np.uint8):
                    scale, zp = d0.get("quantization", (1.0, 0))
                    scale = scale if scale else 1.0
                    q = np.round(arr / scale + zp)
                    if dtype == np.int8:
                        tensor_in = np.clip(q, -128, 127).astype(np.int8)
                    else:
                        tensor_in = np.clip(q, 0, 255).astype(np.uint8)
                elif dtype == np.float16:
                    tensor_in = arr.astype(np.float16)
                else:
                    tensor_in = arr.astype(np.float32)

                interp.set_tensor(d0["index"], tensor_in)
                interp.invoke()
                out_d = out_details[0]
                out_arr = interp.get_tensor(out_d["index"])
                if out_arr.dtype in (np.int8, np.uint8):
                    osc, ozp = out_d.get("quantization", (1.0, 0))
                    osc = osc if osc else 1.0
                    out_arr = (out_arr.astype(np.float32) - float(ozp)) * float(osc)
                else:
                    out_arr = out_arr.astype(np.float32)
                max_prob, hits = _summarize_output(out_arr, task, labels)
                if log_details:
                    print(f"[Verify LiteRT] Uji '{Path(sample_img).name}' -> max_conf={max_prob:.3f} | hits(>=0.20)={len(hits)} {hits[:4]}")
                    if max_prob < 0.20 and task != "face_recognition":
                        print(
                            "[WARN] Skor deteksi di bawah 0.20! Jika memakai pruning (--prune > 0) pada model Nano tanpa fine-tuning, "
                            "jalankan ulang dengan --prune 0.0 atau gunakan --target litert_gpu_fp16."
                        )
        except Exception as exc:
            if log_details:
                print(f"[Verify LiteRT] Model '{model_path.name}' gagal dijalankan di Interpreter: {exc}")
            return -1.0

    elif model_path.suffix.lower() == ".onnx":
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            inps = sess.get_inputs()
            outs = sess.get_outputs()
            if log_details:
                print("[Verify ONNX] Inputs :", [(i.name, i.shape, i.type) for i in inps])
                print("[Verify ONNX] Outputs:", [(o.name, o.shape, o.type) for o in outs])
            if sample_img and inps:
                arr = np.transpose(_load_sample_rgb_letterbox(sample_img, imgsz), (2, 0, 1))[None, ...]
                feed = np.ascontiguousarray(arr, dtype=np.float32)
                if "float16" in str(inps[0].type).lower():
                    feed = feed.astype(np.float16)
                res = sess.run(None, {inps[0].name: feed})
                max_prob, hits = _summarize_output(res[0], task, labels)
                if log_details:
                    print(f"[Verify ONNX] Uji '{Path(sample_img).name}' -> max_conf={max_prob:.3f} | hits(>=0.20)={len(hits)} {hits[:4]}")
                    if max_prob < 0.20 and task != "face_recognition":
                        print("[WARN] Skor deteksi ONNX di bawah 0.20! Coba jalankan tanpa pruning (--prune 0.0).")
        except Exception as exc:
            if log_details:
                print(f"[Verify] Skip ONNX: {exc}")

    return max_prob


def select_best_tflite_candidate(
    candidates: List[Path],
    is_int8: bool,
    is_fp16: bool,
    int8_mode: str,
    task: str,
    imgsz: int,
    labels: List[str],
    calib_images: List[str],
) -> Tuple[Path, str]:
    def infer_precision(p: Path) -> str:
        low = p.name.lower()
        if "int8" in low or "integer_quant" in low:
            return "INT8"
        if "float16" in low or "fp16" in low:
            return "FP16"
        _, _, inspected_prec = inspect_tflite_export(p)
        if inspected_prec != "FP32":
            return inspected_prec
        if is_int8:
            return "INT8"
        return "FP32"

    probed: List[Tuple[Path, float]] = []
    for c in candidates:
        score = verify_exported_model(c, task, imgsz, labels, calib_images, log_details=False)
        probed.append((c, score))

    runnable = [(c, s) for c, s in probed if s >= 0.0]
    pool = runnable if runnable else probed

    if is_int8:
        full_pair = next(((c, s) for c, s in pool if "full_integer_quant" in c.name.lower()), None)
        float_io_pair = next(
            (
                (c, s)
                for c, s in pool
                if ("int8" in c.name.lower() or "integer_quant" in c.name.lower())
                and "full_integer_quant" not in c.name.lower()
            ),
            None,
        )
        if int8_mode == "full_int8" and full_pair is not None:
            return full_pair[0], "INT8"
        if int8_mode == "float_io" and float_io_pair is not None:
            return float_io_pair[0], "INT8"
        if full_pair is not None and float_io_pair is not None:
            conf_full = full_pair[1]
            conf_float_io = float_io_pair[1]
            print(
                f"[NPU INT8 Auto-Select] full_integer_quant max_conf={conf_full:.3f} vs int8(float_io) max_conf={conf_float_io:.3f}"
            )
            if conf_full >= 0.25 or conf_full >= conf_float_io * 0.85:
                print(f"[NPU INT8 Auto-Select] Memilih '{full_pair[0].name}' (Pure INT8 I/O untuk NPU Delegate).")
                return full_pair[0], "INT8"
            print(f"[NPU INT8 Auto-Select] Memilih '{float_io_pair[0].name}' (FP32 I/O + INT8 internal untuk akurasi stabil).")
            return float_io_pair[0], "INT8"
        chosen_pair = full_pair or float_io_pair or pool[0]
        return chosen_pair[0], infer_precision(chosen_pair[0])

    if is_fp16:
        fp16_pair = next(((c, s) for c, s in runnable if "float16" in c.name.lower()), None)
        if fp16_pair is not None:
            return fp16_pair[0], "FP16"
        fp32_pair = next(((c, s) for c, s in runnable if "float32" in c.name.lower()), None)
        if fp32_pair is not None:
            print(
                f"[LiteRT Auto-Select] Varian float16 tidak didukung oleh kernel CONV_2D CPU/Interpreter; "
                f"memilih '{fp32_pair[0].name}' (tetap dijalankan sebagai GPU FP16 oleh LiteRT Android)."
            )
            return fp32_pair[0], "FP32"

    fp32_default = next(((c, s) for c, s in pool if "float32" in c.name.lower()), pool[0])
    return fp32_default[0], infer_precision(fp32_default[0])


def resolve_input_model_path(raw_input: str) -> Optional[Path]:
    """Pastikan path input model (.pt / .onnx) ditemukan, termasuk bobot bawaan Ultralytics."""
    candidate = Path(raw_input)
    if candidate.is_file():
        return candidate

    if candidate.suffix.lower() == ".pt":
        try:
            from ultralytics import YOLO
            from ultralytics.utils import SETTINGS

            wdir = Path(str(SETTINGS.get("weights_dir", ".")))
            if (wdir / candidate.name).is_file():
                return wdir / candidate.name

            if not os.path.isabs(raw_input) and len(candidate.parts) == 1:
                print(f"[Input] Mengunduh / menyelesaikan bobot Ultralytics: {raw_input} ...")
                y = YOLO(raw_input)
                ckpt_p = getattr(y, "ckpt_path", None)
                if ckpt_p and Path(str(ckpt_p)).is_file():
                    return Path(str(ckpt_p))
                if (wdir / candidate.name).is_file():
                    return wdir / candidate.name
                if candidate.is_file():
                    return candidate
        except Exception as exc:
            print(f"[Warn] Gagal menyelesaikan path Ultralytics '{raw_input}': {exc}")

    return None


def export_ultralytics_onnx(yolo, imgsz: int) -> Path:
    """Ekspor model Ultralytics ke FP32 ONNX statis dengan fallback jika simplify/opset gagal."""
    attempts = [
        {"format": "onnx", "imgsz": imgsz, "simplify": True, "dynamic": False, "half": False},
        {"format": "onnx", "imgsz": imgsz, "opset": 17, "simplify": False, "dynamic": False, "half": False},
    ]
    last_exc: Optional[Exception] = None
    for idx, kwargs in enumerate(attempts, start=1):
        try:
            print(f"[Export] Mengekspor ONNX dasar (percobaan {idx}/{len(attempts)}) imgsz={imgsz}...")
            return Path(str(yolo.export(**kwargs)))
        except Exception as exc:
            last_exc = exc
            print(f"[Warn] Ekspor ONNX percobaan {idx} gagal: {exc}")
    assert last_exc is not None
    raise last_exc


def convert_from_pytorch(args: argparse.Namespace, output_dir: Path, base_name: str) -> Tuple[Path, str, List[str], List[str]]:
    from ultralytics import YOLO

    yolo = YOLO(args.input)
    model_names = getattr(yolo, "names", None) or getattr(yolo.model, "names", None)
    labels = load_labels(args.labels, model_names)
    task, decoder = infer_task_and_decoder(args.task, getattr(yolo, "task", None))

    calib_dir = args.calib_dir
    data_yaml = args.data
    needs_calib = args.target in ("litert_npu_int8", "onnx_int8") or args.prune > 0.0 or args.finetune_epochs > 0
    if args.auto_coco_calib and needs_calib and not calib_dir and not data_yaml:
        auto_img_dir, auto_yaml = ensure_coco_calibration_dataset(task)
        if auto_img_dir:
            calib_dir = auto_img_dir
        if auto_yaml and args.target == "litert_npu_int8" and task in ("object_detection", "pose_estimation"):
            data_yaml = auto_yaml

    calib_images = collect_calibration_images(calib_dir, args.calib_samples)
    if calib_images:
        print(f"[Calib] Menggunakan {len(calib_images)} gambar kalibrasi dari '{calib_dir}'.")

    if args.prune > 0.0:
        if args.prune > 0.10 and args.finetune_epochs <= 0:
            print(
                f"[WARN] Pruning {args.prune:.0%} tanpa fine-tuning (--finetune-epochs 0) sangat berisiko "
                f"menjatuhkan confidence model Nano (mis. yolo11n) hingga 0 deteksi. Disarankan --prune 0.0 "
                f"atau aktifkan --finetune-epochs 3."
            )
        zero_w, total_w = apply_pytorch_pruning(
            yolo.model,
            prune_ratio=args.prune,
            method=args.prune_method,
            calib_images=calib_images,
            imgsz=args.imgsz,
        )
        pct = (100.0 * zero_w / total_w) if total_w > 0 else 0.0
        print(f"[Prune] Metode={args.prune_method} | Target={args.prune:.0%} | Sparsity={pct:.1f}%")

        if args.finetune_epochs > 0:
            tune_data = data_yaml or ("coco128.yaml" if len(labels) == 80 else ("coco8-pose.yaml" if task == "pose_estimation" else None))
            if tune_data:
                with tempfile.TemporaryDirectory(prefix="mv_ft_") as ft_tmp:
                    pruned_ckpt = Path(ft_tmp) / "pruned_init.pt"
                    import torch

                    ckpt_obj = getattr(yolo, "ckpt", None) or {}
                    if isinstance(ckpt_obj, dict):
                        ckpt_obj["model"] = yolo.model
                        torch.save(ckpt_obj, pruned_ckpt)
                        ft_yolo = YOLO(str(pruned_ckpt))
                        print(f"[FineTune] Memulihkan bobot pruned selama {args.finetune_epochs} epoch menggunakan '{tune_data}'...")
                        ft_yolo.train(
                            data=tune_data,
                            epochs=args.finetune_epochs,
                            imgsz=args.imgsz,
                            lr0=args.finetune_lr,
                            project=ft_tmp,
                            name="recover",
                            exist_ok=True,
                            plots=False,
                            verbose=False,
                        )
                        best_pt = Path(ft_tmp) / "recover" / "weights" / "best.pt"
                        last_pt = Path(ft_tmp) / "recover" / "weights" / "last.pt"
                        recovered = best_pt if best_pt.is_file() else (last_pt if last_pt.is_file() else None)
                        if recovered:
                            yolo = YOLO(str(recovered))
                            print("[FineTune] Selesai, memakai bobot hasil pemulihan.")
            else:
                print("[Warn] --finetune-epochs > 0 dilewati karena --data tidak diset dan dataset bukan COCO.")

    with tempfile.TemporaryDirectory(prefix="mv_export_") as tmp:
        export_data_yaml = data_yaml
        if not export_data_yaml and args.target == "litert_npu_int8" and calib_images:
            export_data_yaml = build_temp_calib_yaml(calib_images, len(labels), tmp)

        if args.target in ("litert_gpu_fp16", "litert_npu_int8", "litert_cpu_xnnpack"):
            is_int8 = args.target == "litert_npu_int8"
            is_fp16 = args.target == "litert_gpu_fp16"
            precision = "INT8" if is_int8 else ("FP16" if is_fp16 else "FP32")
            export_kwargs = {
                "format": "tflite",
                "imgsz": args.imgsz,
                "half": is_fp16,
                "int8": is_int8,
                "nms": False,
            }
            if is_int8 and export_data_yaml:
                export_kwargs["data"] = export_data_yaml

            print(f"[Export] Mengekspor LiteRT (.tflite) target={args.target} precision={precision} imgsz={args.imgsz}...")
            try:
                raw_exported = yolo.export(**export_kwargs)
                if not raw_exported:
                    raise RuntimeError("yolo.export(format='tflite') mengembalikan path kosong.")
                exported_path = Path(str(raw_exported))
                if exported_path.is_dir():
                    candidates = sorted(exported_path.glob("*.tflite"))
                elif exported_path.is_file():
                    sibling_tflites = sorted(exported_path.parent.glob("*.tflite"))
                    candidates = sibling_tflites if (is_int8 and len(sibling_tflites) > 1) else [exported_path]
                else:
                    raise FileNotFoundError(f"Hasil ekspor TFLite tidak ditemukan di: {exported_path}")

                if not candidates:
                    raise FileNotFoundError(f"Tidak ditemukan file .tflite di {exported_path}")

                selected_path, actual_precision = select_best_tflite_candidate(
                    candidates=candidates,
                    is_int8=is_int8,
                    is_fp16=is_fp16,
                    int8_mode=args.int8_mode,
                    task=task,
                    imgsz=args.imgsz,
                    labels=labels,
                    calib_images=calib_images,
                )
                dest_path = output_dir / f"{base_name}_{args.target}_{args.imgsz}.tflite"
                shutil.copy2(selected_path, dest_path)
                detected_layout, detected_io, detected_prec = inspect_tflite_export(dest_path)
                final_precision = "INT8" if (is_int8 and detected_prec == "INT8") else actual_precision
                print(
                    f"[Export] LiteRT siap: layout={detected_layout} | io={detected_io} | precision={final_precision}"
                )
                write_manifest_and_labels(
                    dest_path, task, decoder, final_precision, args.imgsz, detected_layout, labels
                )
                return dest_path, task, labels, calib_images
            except Exception as exc:
                print(
                    f"[Warn] Ekspor langsung Ultralytics TFLite gagal ({exc}). "
                    f"Beralih ke fallback aman: PyTorch -> ONNX -> onnx2tf -> TFLiteConverter..."
                )
                exported_onnx = export_ultralytics_onnx(yolo, args.imgsz)
                dest = finalize_onnx_target(
                    exported_onnx, args, output_dir, base_name, task, decoder, labels, calib_images
                )
                return dest, task, labels, calib_images

        # Ekspor ONNX FP32 dasar terlebih dahulu (aman di CPU maupun GPU), lalu kuantisasi / konversi FP16
        exported_onnx = export_ultralytics_onnx(yolo, args.imgsz)
        dest = finalize_onnx_target(
            exported_onnx, args, output_dir, base_name, task, decoder, labels, calib_images
        )
        return dest, task, labels, calib_images


def finalize_onnx_target(
    onnx_src: Path,
    args: argparse.Namespace,
    output_dir: Path,
    base_name: str,
    task: str,
    decoder: str,
    labels: List[str],
    calib_images: List[str],
) -> Path:
    import numpy as np
    import onnx

    if args.target == "onnx_fp16":
        dest_path = output_dir / f"{base_name}_onnx_fp16_{args.imgsz}.onnx"
        model = onnx.load(str(onnx_src))
        has_fp16 = any(t.data_type == onnx.TensorProto.FLOAT16 for t in model.graph.input)
        if not has_fp16:
            from onnxconverter_common import float16

            model = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model, str(dest_path))
        write_manifest_and_labels(dest_path, task, decoder, "FP16", args.imgsz, "NCHW", labels)
        return dest_path

    if args.target == "onnx_int8":
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_dynamic,
            quantize_static,
        )
        from PIL import Image

        dest_path = output_dir / f"{base_name}_onnx_int8_{args.imgsz}.onnx"
        model = onnx.load(str(onnx_src))
        input_name = model.graph.input[0].name

        if calib_images:
            class ImageFolderCalibrationReader(CalibrationDataReader):
                def __init__(self, paths: List[str], tensor_name: str, size: int) -> None:
                    self.paths = paths
                    self.tensor_name = tensor_name
                    self.size = size
                    self.idx = 0

                def get_next(self):
                    if self.idx >= len(self.paths):
                        return None
                    p = self.paths[self.idx]
                    self.idx += 1
                    with Image.open(p) as im:
                        rgb = im.convert("RGB").resize((self.size, self.size))
                        arr = np.asarray(rgb, dtype=np.float32) / 255.0
                        nchw = np.transpose(arr, (2, 0, 1))[None, ...]
                    return {self.tensor_name: np.ascontiguousarray(nchw, dtype=np.float32)}

            print(f"[Quantize] Menjalankan ONNX Static QDQ INT8 (Conv/MatMul) menggunakan {len(calib_images)} foto kalibrasi...")
            quantize_static(
                model_input=str(onnx_src),
                model_output=str(dest_path),
                calibration_data_reader=ImageFolderCalibrationReader(calib_images, input_name, args.imgsz),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                calibrate_method=CalibrationMethod.MinMax,
            )
        else:
            print("[Quantize] Gambar kalibrasi kosong; memakai quantize_dynamic QUInt8 pada Conv/MatMul...")
            quantize_dynamic(
                model_input=str(onnx_src),
                model_output=str(dest_path),
                weight_type=QuantType.QUInt8,
            )

        write_manifest_and_labels(dest_path, task, decoder, "INT8", args.imgsz, "NCHW", labels)
        return dest_path

    # Target LiteRT (.tflite) dari input .onnx via onnx2tf
    import inspect
    import onnx2tf
    import tensorflow as tf

    with tempfile.TemporaryDirectory(prefix="mv_onnx2tf_") as tf_dir:
        print(f"[Convert] Mengonversi .onnx -> SavedModel -> LiteRT (.tflite) via onnx2tf...")
        sig_params = inspect.signature(onnx2tf.convert).parameters
        conv_kwargs = {
            "input_onnx_file_path": str(onnx_src),
            "output_folder_path": tf_dir,
        }
        if "non_verbose" in sig_params:
            conv_kwargs["non_verbose"] = True
        if args.target == "litert_npu_int8" and "output_integer_quantized_tflite" in sig_params:
            conv_kwargs["output_integer_quantized_tflite"] = True
        try:
            onnx2tf.convert(**conv_kwargs)
        except Exception as exc:
            print(f"[Warn] onnx2tf opsi lanjutan gagal ({exc}); mencoba panggilan standar...")
            onnx2tf.convert(
                input_onnx_file_path=str(onnx_src),
                output_folder_path=tf_dir,
            )

        dest_path = output_dir / f"{base_name}_{args.target}_{args.imgsz}.tflite"
        precision = "FP32"

        saved_model_pb = Path(tf_dir) / "saved_model.pb"
        if saved_model_pb.is_file():
            converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            if args.target == "litert_gpu_fp16":
                converter.target_spec.supported_types = [tf.float16]
                precision = "FP16"
            elif args.target == "litert_npu_int8":
                precision = "INT8"
                rep_imgs = calib_images or find_builtin_sample_images()
                if rep_imgs:
                    from PIL import Image

                    def representative_dataset():
                        for p in rep_imgs:
                            with Image.open(p) as im:
                                rgb = im.convert("RGB").resize((args.imgsz, args.imgsz))
                                arr = (np.asarray(rgb, dtype=np.float32) / 255.0)[None, ...]
                                yield [np.ascontiguousarray(arr, dtype=np.float32)]

                    converter.representative_dataset = representative_dataset
                    if args.int8_mode != "float_io":
                        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                        converter.inference_input_type = tf.int8
                        converter.inference_output_type = (
                            tf.int8 if args.int8_mode == "full_int8" else tf.float32
                        )
                else:
                    print("[Warn] --calib-dir kosong; memakai dynamic range INT8 TFLite.")

            tflite_bytes = converter.convert()
            dest_path.write_bytes(tflite_bytes)
        else:
            emitted = sorted(Path(tf_dir).glob("*.tflite"))
            if not emitted:
                raise FileNotFoundError(f"onnx2tf tidak menghasilkan saved_model.pb maupun .tflite di {tf_dir}")
            is_int8 = args.target == "litert_npu_int8"
            is_fp16 = args.target == "litert_gpu_fp16"
            chosen, precision = select_best_tflite_candidate(
                emitted, is_int8, is_fp16, args.int8_mode, task, args.imgsz, labels, calib_images
            )
            shutil.copy2(chosen, dest_path)

        detected_layout, _, _ = inspect_tflite_export(dest_path)
        write_manifest_and_labels(dest_path, task, decoder, precision, args.imgsz, detected_layout, labels)
        return dest_path


def convert_from_onnx(args: argparse.Namespace, output_dir: Path, base_name: str) -> Tuple[Path, str, List[str], List[str]]:
    import onnx

    onnx_path = Path(args.input)
    model = onnx.load(str(onnx_path))

    embedded_names: Optional[Dict[int, str]] = None
    for prop in model.metadata_props:
        if prop.key == "names":
            try:
                import ast

                parsed = ast.literal_eval(prop.value)
                if isinstance(parsed, dict):
                    embedded_names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, list):
                    embedded_names = {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                pass

    labels = load_labels(args.labels, embedded_names)
    task, decoder = infer_task_and_decoder(args.task, None)

    calib_dir = args.calib_dir
    if args.auto_coco_calib and args.target in ("litert_npu_int8", "onnx_int8") and not calib_dir:
        auto_img_dir, _ = ensure_coco_calibration_dataset(task)
        if auto_img_dir:
            calib_dir = auto_img_dir

    calib_images = collect_calibration_images(calib_dir, args.calib_samples)
    if calib_images:
        print(f"[Calib] Menggunakan {len(calib_images)} gambar kalibrasi dari '{calib_dir}'.")

    dest = finalize_onnx_target(onnx_path, args, output_dir, base_name, task, decoder, labels, calib_images)
    return dest, task, labels, calib_images


def main() -> int:
    args = parse_args()
    resolved_input = resolve_input_model_path(args.input)
    if resolved_input is None or not resolved_input.is_file():
        print(f"Error: file input tidak ditemukan: {args.input}", file=sys.stdout, flush=True)
        return 1

    args.input = str(resolved_input)
    input_path = resolved_input
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = args.name or input_path.stem

    if input_path.suffix.lower() == ".pt":
        out_model, task, labels, calib_images = convert_from_pytorch(args, output_dir, base_name)
    elif input_path.suffix.lower() == ".onnx":
        out_model, task, labels, calib_images = convert_from_onnx(args, output_dir, base_name)
    else:
        print(f"Error: ekstensi '{input_path.suffix}' tidak didukung. Gunakan .pt atau .onnx.", file=sys.stdout, flush=True)
        return 1

    if not args.skip_verify:
        verify_exported_model(out_model, task, args.imgsz, labels, calib_images)

    size_mb = out_model.stat().st_size / (1024 * 1024)
    print("\n=== Konversi Selesai ===")
    print(f"Model   : {out_model} ({size_mb:.2f} MB)")
    print(f"Manifest: {out_model.with_suffix('.json')}")
    print(f"Labels  : {out_model.with_suffix('.txt')}")
    print("Langkah berikut: salin file model ke HP lalu tekan Models -> Import .tflite / .onnx")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise SystemExit(1)
