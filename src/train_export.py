import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/yolo/data.yaml")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--pt-path", default="models/best.pt")
    args = parser.parse_args()

    Path("models").mkdir(parents=True, exist_ok=True)
    pt_dst = Path(args.pt_path)

    if not args.export_only:
        model = YOLO(args.weights)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project="runs/neu_det",
            name="yolo11n_exp",
        )
        best_src = Path(results.save_dir) / "weights" / "best.pt"
        pt_dst.write_bytes(best_src.read_bytes())
        print(f"Saved checkpoint: {pt_dst}")

    exporter = YOLO(str(pt_dst))
    exported = Path(
        exporter.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, device="cpu")
    )
    onnx_dst = Path("models/best.onnx")
    if exported.resolve() != onnx_dst.resolve():
        onnx_dst.write_bytes(exported.read_bytes())
    print(f"Ready ONNX model: {onnx_dst}")


if __name__ == "__main__":
    main()
