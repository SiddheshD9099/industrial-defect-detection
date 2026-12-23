import argparse
import csv
import glob
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def letterbox(img: np.ndarray, new_shape: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (new_shape - nw) // 2, (new_shape - nh) // 2
    canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas


def postprocess_yolo(
    pred: np.ndarray, conf_min: float, iou_thres: float
) -> list[tuple[list[float], float, int]]:
    preds = np.squeeze(pred, axis=0).T
    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:]
    cls_ids = np.argmax(scores_all, axis=1)
    confs = scores_all[np.arange(len(cls_ids)), cls_ids]

    mask = confs >= conf_min
    boxes_xywh, confs, cls_ids = boxes_xywh[mask], confs[mask], cls_ids[mask]
    if len(confs) == 0:
        return []

    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    indices = cv2.dnn.NMSBoxes(
        boxes_xyxy.tolist(), confs.tolist(), score_threshold=conf_min, nms_threshold=iou_thres
    )
    if len(indices) == 0:
        return []

    return [
        (boxes_xyxy[idx].tolist(), float(confs[idx]), int(cls_ids[idx]))
        for idx in np.array(indices).flatten()
    ]


def init_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            triage_bucket TEXT,
            top_defect TEXT,
            max_conf REAL,
            detection_count INTEGER,
            latency_ms REAL,
            reviewer_status TEXT DEFAULT 'PENDING'
        )
        """
    )
    conn.commit()
    return conn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/triage.yaml")
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    src = Path(args.source)
    files = sorted(glob.glob(str(src / "*.*"))) if src.is_dir() else sorted(glob.glob(args.source))
    files = [f for f in files if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]

    sess = ort.InferenceSession(cfg["model_onnx"], providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    imgsz = int(cfg["imgsz"])

    conn = init_db(cfg["db_path"])
    sample_dir = Path("outputs/samples")
    sample_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    latencies = []

    for idx, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            continue
        blob = letterbox(img, imgsz)
        x = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]

        t0 = time.perf_counter()
        out = sess.run(None, {input_name: x})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx > 0:  # exclude cold-start warmup frame from benchmark stats
            latencies.append(dt_ms)

        dets = postprocess_yolo(out, float(cfg["conf_review_min"]), float(cfg["iou_nms"]))
        if not dets:
            bucket, top_defect, max_conf = "PASS", "none", 0.0
        else:
            _, max_conf, best_cls = max(dets, key=lambda d: d[1])
            top_defect = CLASSES[best_cls] if best_cls < len(CLASSES) else str(best_cls)
            bucket = "AUTO_FLAG" if max_conf >= float(cfg["conf_auto_flag"]) else "HUMAN_REVIEW"

            vis = blob.copy()
            for box, c, cls_id in dets:
                x1, y1, x2, y2 = map(int, box)
                label = f"{CLASSES[cls_id]} {c:.2f}"
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 255), 2)
                cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
            cv2.imwrite(str(sample_dir / Path(f).name), vis)

        name = Path(f).name
        rows.append((name, bucket, top_defect, round(max_conf, 4), len(dets), round(dt_ms, 2), "PENDING"))
        conn.execute(
            """
            INSERT INTO inspections (image_name, triage_bucket, top_defect, max_conf, detection_count, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, bucket, top_defect, max_conf, len(dets), dt_ms),
        )

    conn.commit()
    conn.close()

    Path(cfg["report_csv"]).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["report_csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_name", "triage_bucket", "top_defect", "max_conf", "detection_count", "latency_ms", "reviewer_status"])
        writer.writerows(rows)

    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

    html_rows = "\n".join(
        f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4]}</td><td>{r[5]}</td></tr>"
        for r in rows
    )
    Path(cfg["report_html"]).write_text(
        f"""<!doctype html><html><body>
        <h2>Steel Defect Inspection Report</h2>
        <p>Images: {len(rows)} | CPU ONNX p50: {p50:.1f} ms | p95: {p95:.1f} ms</p>
        <table border="1" cellpadding="6">
          <tr><th>Image</th><th>Triage</th><th>Top Defect</th><th>Max Conf</th><th>Boxes</th><th>ms</th></tr>
          {html_rows}
        </table></body></html>""",
        encoding="utf-8",
    )

    print(f"Processed {len(rows)} images | CPU ONNX p50={p50:.1f} ms, p95={p95:.1f} ms")


if __name__ == "__main__":
    main()