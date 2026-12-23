import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

RAW_ROOT = Path("data/raw/NEU-DET")
YOLO_ROOT = Path("data/yolo")


def normalize_label(raw: str) -> str:
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def class_to_id(raw: str) -> int | None:
    norm = normalize_label(raw)
    aliases = {
        "rolled_in_scale": "rolled-in_scale",
        "rolledin_scale": "rolled-in_scale",
        "pitted": "pitted_surface",
    }
    canonical = aliases.get(norm, norm)
    return CLASS_TO_ID.get(canonical)


def convert_xml_to_yolo(xml_path: Path, out_txt: Path) -> int:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        return 0
    w = float(size.findtext("width", "0"))
    h = float(size.findtext("height", "0"))
    if w <= 0 or h <= 0:
        return 0

    lines: list[str] = []
    for obj in root.findall("object"):
        cls_id = class_to_id(obj.findtext("name") or "")
        if cls_id is None:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))

        xc = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / w))
        yc = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / h))
        bw = max(0.0, min(1.0, (xmax - xmin) / w))
        bh = max(0.0, min(1.0, (ymax - ymin) / h))
        if bw > 0 and bh > 0:
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def build_xml_index(raw_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for xml_file in raw_root.rglob("*.xml"):
        index.setdefault(xml_file.stem, xml_file)
    return index


def process_split(src_split: Path, dst_split: str, xml_index: dict[str, Path]) -> None:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(p for p in src_split.rglob("*") if p.suffix.lower() in exts)
    dst_img = YOLO_ROOT / "images" / dst_split
    dst_lbl = YOLO_ROOT / "labels" / dst_split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    matched_xml = 0
    total_boxes = 0
    for img in images:
        out_name = f"{img.parent.name}_{img.name}" if img.parent != src_split else img.name
        shutil.copy2(img, dst_img / out_name)

        xml_path = xml_index.get(img.stem)
        out_txt = dst_lbl / f"{Path(out_name).stem}.txt"
        if xml_path is not None:
            matched_xml += 1
            total_boxes += convert_xml_to_yolo(xml_path, out_txt)
        else:
            out_txt.write_text("", encoding="utf-8")

    print(f"[{dst_split}] images={len(images)} matched_xml={matched_xml} boxes={total_boxes}")


def main() -> None:
    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"Missing {RAW_ROOT}")

    xml_index = build_xml_index(RAW_ROOT)
    print(f"Indexed {len(xml_index)} XML files under {RAW_ROOT}")

    for raw_split, yolo_split in [("train", "train"), ("validation", "val")]:
        src_split = RAW_ROOT / raw_split
        if src_split.exists():
            process_split(src_split, yolo_split, xml_index)
        else:
            print(f"Warning: {src_split} does not exist")

    yaml_content = (
        f"path: {YOLO_ROOT.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )
    (YOLO_ROOT / "data.yaml").write_text(yaml_content, encoding="utf-8")
    print("Wrote data/yolo/data.yaml")


if __name__ == "__main__":
    main()