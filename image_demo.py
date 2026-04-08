"""
单张图片 YOLO 检测 Demo
输入图片 → 缩放到 2400x1080 → YOLO 推理 → 打印检测结果与耗时
"""

import time
from pathlib import Path
from PIL import Image
import numpy as np
from ultralytics import YOLO


MODEL_PATH = r"/Users/jinfan/Desktop/pj1/best.pt"
IMAGE_PATH = r"/Users/jinfan/Desktop/pj1/1.jpg"
TARGET_SIZE = (2400, 1080)
INFER_IMGSZ = 1440
CONF_THRESH = 0.2
IOU_THRESH = 0.45


def main():
    # ========= 1) 加载模型 =========
    t0 = time.perf_counter()
    model = YOLO(MODEL_PATH)
    t_load = time.perf_counter()

    # ========= 2) 读取并缩放图片 =========
    img = Image.open(IMAGE_PATH)
    orig_w, orig_h = img.size
    print(f"原始尺寸: {orig_w} x {orig_h}")

    img_resized = img.resize(TARGET_SIZE, Image.LANCZOS)
    print(f"缩放尺寸: {img_resized.size[0]} x {img_resized.size[1]}")
    t_resize = time.perf_counter()

    source = np.array(img_resized)

    # ========= 3) 预热推理（不计入性能统计） =========
    print("\n预热中...")
    model.predict(source=source, verbose=False, imgsz=INFER_IMGSZ, conf=CONF_THRESH, iou=IOU_THRESH)
    print("预热完成\n")

    # ========= 4) 正式推理（计时） =========
    t_warmup = time.perf_counter()
    results = model.predict(
        source=source,
        verbose=False,
        imgsz=INFER_IMGSZ,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
    )
    t_infer = time.perf_counter()

    # ========= 5) 解析检测结果 =========
    r0 = results[0]
    names_map = getattr(r0, "names", None) or getattr(model, "names", None) or {}
    dets = []

    if r0.boxes is not None:
        boxes = r0.boxes
        for i in range(len(boxes)):
            b = boxes[i]
            xyxy = b.xyxy[0].tolist()
            conf_v = float(b.conf[0].item()) if b.conf is not None else None
            cls_id = int(b.cls[0].item()) if b.cls is not None else None
            name = names_map.get(cls_id, str(cls_id))
            dets.append({
                "class_id": cls_id,
                "class_name": name,
                "confidence": conf_v,
                "bbox_xyxy": [round(v, 1) for v in xyxy],
            })
    t_parse = time.perf_counter()

    # ========= 6) 打印结果 =========
    ms = lambda a, b: (b - a) * 1000.0

    print(f"\n共检测到 {len(dets)} 个目标:")
    print("-" * 60)
    for d in dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        print(
            f"  {d['class_name']:>4s}  conf={d['confidence']:.3f}  "
            f"bbox=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]"
        )
    print("-" * 60)

    print(f"\n===== 耗时统计 =====")
    print(f"  模型加载:  {ms(t0, t_load):>8.1f} ms")
    print(f"  图片缩放:  {ms(t_load, t_resize):>8.1f} ms")
    print(f"  预热推理:  {ms(t_resize, t_warmup):>8.1f} ms")
    print(f"  YOLO 推理: {ms(t_warmup, t_infer):>8.1f} ms")
    print(f"  结果解析:  {ms(t_infer, t_parse):>8.1f} ms")
    print(f"  总耗时:    {ms(t0, t_parse):>8.1f} ms")


if __name__ == "__main__":
    main()
