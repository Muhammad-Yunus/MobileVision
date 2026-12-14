#!/usr/bin/env python3
"""
Mobile Vision — Model Conversion, Pruning & Quantization Studio CLI
===================================================================
Mengonversi model PyTorch/Ultralytics (.pt) atau ONNX (.onnx) ke format
LiteRT (.tflite GPU FP16 / NPU INT8 / XNNPACK SIMD) atau ONNX Mobile (.onnx INT8 / FP16)
dengan L1/Structured Pruning, BatchNorm recalibration, kalibrasi INT8, dan otomatis
membuat companion <model>.json (ModelManifest) + <model>.txt (labels) siap import di Android.

Contoh pakai:
  # 1. LiteRT GPU FP16 + 25% pruning + input 416x416 (Rekomendasi FPS tertinggi untuk yolo11n)
  python tools/convert_model.py --input yolo11n.pt --target litert_gpu_fp16 --imgsz 416 --prune 0.25

  # 2. LiteRT NPU/NEON Full-INT8 terkalibrasi dari folder foto kamera
  python tools/convert_model.py --input yolo11n.pt --target litert_npu_int8 --imgsz 416 --prune 0.20 --calib-dir ./calib_images

  # 3. ONNX Static INT8 (untuk ONNX Runtime XNNPACK / NNAPI)
  python tools/convert_model.py --input yolo11n.onnx --target onnx_int8 --imgsz 416 --calib-dir ./calib_images
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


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
        "--prune",
        type=float,
        default=0.0,
        help="Rasio pruning bobot Conv2d pada .pt (0.0 - 0.60, mis. 0.25 = 25%% bobot dipangkas).",
    )
    parser.add_argument(
        "--prune-method",
        choices=["structured", "unstructured"],
        default="structured",
        help="Metode pruning PyTorch: 'structured' (filter L2 channel) atau 'unstructured' (global L1).",
    )
    parser.add_argument("--data", default=None, help="Path dataset .yaml Ultralytics untuk kalibrasi INT8 / fine-tune.")
    parser.add_argument("--calib-dir", default=None, help="Folder berisi foto .jpg/.png untuk kalibrasi INT8 & BN recalibration.")
    parser.add_argument("--calib-samples", type=int, default=64, help="Jumlah maksimum gambar kalibrasi.")
    parser.add_argument(
        "--task",
        choices=["auto", "object_detection", "pose_estimation", "classification", "face_recognition"],
        default="auto",
        help="Task manifest output.",
    )
    parser.add_argument("--labels", default=None, help="Path opsional file .txt daftar label (1 kelas per baris).")
    parser.add_argument("--output-dir", default="./converted_models", help="Folder output hasil konversi.")
    parser.add_argument("--name", default=None, help="Nama dasar output file (tanpa ekstensi).")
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
    tanpa merusak head deteksi (Detect/Pose/Classify), lalu melakukan fuse mask &
    rekalibrasi statistik BatchNorm bila gambar kalibrasi tersedia.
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
            # Hindari layer akhir head deteksi (cv2/cv3/dfl/proto/head) agar akurasi bbox tetap stabil
            lower = name.lower()
            is_head = any(tok in lower for tok in ("dfl", "cv2", "cv3", ".m.22", ".23.", "detect", "pose", "proto"))
            if not is_head and module.out_channels >= 16 and module.weight.numel() >= 256:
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

    # Hitung sparsity aktual
    total_weights = 0
    zero_weights = 0
    for _, conv in eligible_convs:
        w = conv.weight.detach()
        total_weights += w.numel()
        zero_weights += int((w == 0).sum().item())

    # BatchNorm running stats recalibration jika foto kalibrasi tersedia
    if calib_images:
        import numpy as np
        from PIL import Image

        torch_model.train()
        for m in torch_model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None  # cumulative moving average

        try:
            model_device = next(torch_model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        with torch.no_grad():
            for img_path in calib_images[:24]:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB").resize((imgsz, imgsz))
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(model_device)
                    torch_model(tensor)

        torch_model.eval()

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


def convert_from_pytorch(args: argparse.Namespace, output_dir: Path, base_name: str) -> Path:
    from ultralytics import YOLO

    yolo = YOLO(args.input)
    calib_images = collect_calibration_images(args.calib_dir, args.calib_samples)

    if args.prune > 0.0:
        zero_w, total_w = apply_pytorch_pruning(
            yolo.model,
            prune_ratio=args.prune,
            method=args.prune_method,
            calib_images=calib_images,
            imgsz=args.imgsz,
        )
        pct = (100.0 * zero_w / total_w) if total_w > 0 else 0.0
        print(f"[Prune] Metode={args.prune_method} | Target={args.prune:.0%} | Sparsity backbone={pct:.1f}%")

    model_names = getattr(yolo, "names", None) or getattr(yolo.model, "names", None)
    labels = load_labels(args.labels, model_names)
    task, decoder = infer_task_and_decoder(args.task, getattr(yolo, "task", None))

    with tempfile.TemporaryDirectory(prefix="mv_export_") as tmp:
        data_yaml = args.data
        if not data_yaml and args.target == "litert_npu_int8" and calib_images:
            data_yaml = build_temp_calib_yaml(calib_images, len(labels), tmp)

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
            if is_int8 and data_yaml:
                export_kwargs["data"] = data_yaml

            print(f"[Export] Mengekspor LiteRT (.tflite) target={args.target} precision={precision} imgsz={args.imgsz}...")
            exported_path = Path(yolo.export(**export_kwargs))
            if exported_path.is_dir():
                candidates = sorted(exported_path.glob("*.tflite"))
                if not candidates:
                    raise FileNotFoundError(f"Tidak ditemukan file .tflite di {exported_path}")
                tag = "int8" if is_int8 else ("float16" if is_fp16 else "float32")
                exported_path = next((c for c in candidates if tag in c.name.lower()), candidates[0])
            dest_path = output_dir / f"{base_name}_{args.target}_{args.imgsz}.tflite"
            shutil.copy2(exported_path, dest_path)
            write_manifest_and_labels(
                dest_path, task, decoder, precision, args.imgsz, "NHWC", labels
            )
            return dest_path

        # ONNX targets from .pt
        print(f"[Export] Mengekspor ONNX dasar imgsz={args.imgsz} opset=18...")
        exported_onnx = Path(
            yolo.export(
                format="onnx",
                imgsz=args.imgsz,
                opset=18,
                simplify=True,
                dynamic=False,
                half=(args.target == "onnx_fp16"),
            )
        )
        return finalize_onnx_target(
            exported_onnx, args, output_dir, base_name, task, decoder, labels, calib_images
        )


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
        # Jika masih FP32, konversi aman ke FP16 (jaga I/O ops tetap kompatibel)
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

            print(f"[Quantize] Menjalankan ONNX Static QDQ INT8 menggunakan {len(calib_images)} foto kalibrasi...")
            quantize_static(
                model_input=str(onnx_src),
                model_output=str(dest_path),
                calibration_data_reader=ImageFolderCalibrationReader(calib_images, input_name, args.imgsz),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
            )
        else:
            print("[Quantize] --calib-dir tidak diset; memakai quantize_dynamic QUInt8 pada Conv/MatMul...")
            quantize_dynamic(
                model_input=str(onnx_src),
                model_output=str(dest_path),
                weight_type=QuantType.QUInt8,
            )

        write_manifest_and_labels(dest_path, task, decoder, "INT8", args.imgsz, "NCHW", labels)
        return dest_path

    # Target LiteRT (.tflite) dari input .onnx via onnx2tf
    import onnx2tf
    import tensorflow as tf

    with tempfile.TemporaryDirectory(prefix="mv_onnx2tf_") as tf_dir:
        print(f"[Convert] Mengonversi .onnx -> SavedModel -> LiteRT (.tflite) via onnx2tf...")
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_src),
            output_folder_path=tf_dir,
            non_verbose=True,
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        precision = "FP32"

        if args.target == "litert_gpu_fp16":
            converter.target_spec.supported_types = [tf.float16]
            precision = "FP16"
        elif args.target == "litert_npu_int8":
            precision = "INT8"
            if calib_images:
                from PIL import Image

                def representative_dataset():
                    for p in calib_images:
                        with Image.open(p) as im:
                            rgb = im.convert("RGB").resize((args.imgsz, args.imgsz))
                            arr = (np.asarray(rgb, dtype=np.float32) / 255.0)[None, ...]
                            yield [np.ascontiguousarray(arr, dtype=np.float32)]

                converter.representative_dataset = representative_dataset
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            else:
                print("[Warn] --calib-dir kosong; memakai dynamic range INT8 TFLite.")

        tflite_bytes = converter.convert()
        dest_path = output_dir / f"{base_name}_{args.target}_{args.imgsz}.tflite"
        dest_path.write_bytes(tflite_bytes)
        write_manifest_and_labels(dest_path, task, decoder, precision, args.imgsz, "NHWC", labels)
        return dest_path


def convert_from_onnx(args: argparse.Namespace, output_dir: Path, base_name: str) -> Path:
    import onnx

    onnx_path = Path(args.input)
    model = onnx.load(str(onnx_path))

    # Ekstrak metadata Ultralytics names jika ada di custom_metadata_map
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
    calib_images = collect_calibration_images(args.calib_dir, args.calib_samples)
    return finalize_onnx_target(onnx_path, args, output_dir, base_name, task, decoder, labels, calib_images)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Error: file input tidak ditemukan: {input_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = args.name or input_path.stem

    if input_path.suffix.lower() == ".pt":
        out_model = convert_from_pytorch(args, output_dir, base_name)
    elif input_path.suffix.lower() == ".onnx":
        out_model = convert_from_onnx(args, output_dir, base_name)
    else:
        print(f"Error: ekstensi '{input_path.suffix}' tidak didukung. Gunakan .pt atau .onnx.", file=sys.stderr)
        return 1

    size_mb = out_model.stat().st_size / (1024 * 1024)
    print("\n=== Konversi Selesai ===")
    print(f"Model   : {out_model} ({size_mb:.2f} MB)")
    print(f"Manifest: {out_model.with_suffix('.json')}")
    print(f"Labels  : {out_model.with_suffix('.txt')}")
    print("Langkah berikut: salin file model ke HP lalu tekan Models -> Import .tflite / .onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
