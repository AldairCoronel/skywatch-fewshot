"""Prepara DUT Anti-UAV para el proyecto SkyWatch.

1. Descarga (opcional) los zips oficiales train/val/test desde Google Drive.
2. Convierte las anotaciones Pascal VOC (XML) a formato YOLO.
3. Arma los subconjuntos anidados de 100, 200 y 300 imagenes de train (100 c 200 c 300),
   un val fijo y el test oficial completo.
4. Guarda estadisticas de la base de datos en stats.json.

Uso: python prepare_data.py --raw /content/raw --out /content/data [--download]
"""
import argparse, json, random, shutil, subprocess, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

DRIVE_IDS = {  # del README oficial: github.com/wangdongdut/DUT-Anti-UAV
    "train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",
    "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",
    "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SIZES = (100, 200, 300)
SEED = 0


def download(raw: Path):
    raw.mkdir(parents=True, exist_ok=True)
    for split, fid in DRIVE_IDS.items():
        z = raw / f"{split}.zip"
        d = raw / split
        if d.exists() and any(d.rglob("*.xml")):
            print(f"[ok] {split} ya esta extraido")
            continue
        if not z.exists():
            print(f"[descarga] {split} ...")
            r = subprocess.run([sys.executable, "-m", "gdown", fid, "-O", str(z)])
            if r.returncode != 0 or not z.exists():
                raise SystemExit(
                    f"No se pudo descargar {split} con gdown (posible cuota de Drive). "
                    f"Origen: https://drive.google.com/open?id={fid} | destino esperado: {z}"
                )
        print(f"[unzip] {split}")
        with zipfile.ZipFile(z) as f:
            f.extractall(d)
        z.unlink()


def parse_xml(x: Path):
    """Regresa (w, h, [cajas en pixeles xmin,ymin,xmax,ymax], n_descartadas)."""
    root = ET.parse(x).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes, bad = [], 0
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            bad += 1
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            bad += 1
            continue
        boxes.append([x1, y1, x2, y2])
    return w, h, boxes, bad


def collect(split_dir: Path):
    """Empareja cada XML con su imagen por nombre de archivo (sin importar las carpetas)."""
    imgs = {p.stem: p for p in split_dir.rglob("*") if p.suffix.lower() in IMG_EXT}
    items, stats = [], dict(xml=0, sin_imagen=0, sin_cajas=0, cajas_descartadas=0)
    for x in sorted(split_dir.rglob("*.xml")):
        stats["xml"] += 1
        img = imgs.get(x.stem)
        if img is None:
            stats["sin_imagen"] += 1
            continue
        w, h, boxes, bad = parse_xml(x)
        if w <= 0 or h <= 0:
            from PIL import Image
            with Image.open(img) as im:
                w, h = im.size
        good = []
        for x1, y1, x2, y2 in boxes:
            x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
            if x2 - x1 < 1 or y2 - y1 < 1:
                bad += 1
                continue
            good.append([x1, y1, x2, y2])
        stats["cajas_descartadas"] += bad
        if not good:
            stats["sin_cajas"] += 1
            continue
        items.append(dict(img=img, w=w, h=h, boxes=good))
    return items, stats


def write_split(items, out: Path, name: str):
    di, dl = out / "images" / name, out / "labels" / name
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    for it in items:
        dst = di / it["img"].name
        if not dst.exists():
            shutil.copy2(it["img"], dst)
        lines = []
        for x1, y1, x2, y2 in it["boxes"]:
            cx, cy = (x1 + x2) / 2 / it["w"], (y1 + y2) / 2 / it["h"]
            bw, bh = (x2 - x1) / it["w"], (y2 - y1) / it["h"]
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (dl / (it["img"].stem + ".txt")).write_text("\n".join(lines) + "\n")
    return di


def describe(items):
    """Estadisticas para la seccion de base de datos."""
    import statistics as st
    n_boxes = [len(i["boxes"]) for i in items]
    rel, side640 = [], []
    for i in items:
        for x1, y1, x2, y2 in i["boxes"]:
            rel.append((x2 - x1) * (y2 - y1) / (i["w"] * i["h"]))
            s = 640 / max(i["w"], i["h"])  # lado de la caja ya reescalada a 640
            side640.append((((x2 - x1) * s) * ((y2 - y1) * s)) ** 0.5)
    res = {}
    for i in items:
        k = f'{i["w"]}x{i["h"]}'
        res[k] = res.get(k, 0) + 1
    top = dict(sorted(res.items(), key=lambda kv: -kv[1])[:8])
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    return dict(
        imagenes=len(items), cajas=sum(n_boxes), cajas_por_imagen_media=round(st.mean(n_boxes), 3),
        imagenes_con_mas_de_una_caja=sum(n > 1 for n in n_boxes),
        area_relativa_mediana=q(rel, .5), area_relativa_p10=q(rel, .1), area_relativa_p90=q(rel, .9),
        frac_cajas_area_menor_1pct=round(sum(r < 0.01 for r in rel) / len(rel), 4),
        lado_a_640_mediana_px=round(q(side640, .5), 1),
        frac_cajas_menores_32px_a_640=round(sum(s < 32 for s in side640) / len(side640), 4),
        frac_cajas_menores_16px_a_640=round(sum(s < 16 for s in side640) / len(side640), 4),
        ancho_min=min(i["w"] for i in items), ancho_max=max(i["w"] for i in items),
        alto_min=min(i["h"] for i in items), alto_max=max(i["h"] for i in items),
        resoluciones_mas_comunes=top,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--val-size", type=int, default=500)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if a.download:
        download(raw)
    out.mkdir(parents=True, exist_ok=True)
    stats, data = {}, {}
    for split in ("train", "val", "test"):
        items, s = collect(raw / split)
        if not items:
            raise SystemExit(f"No hay imagenes con anotacion en {raw/split}")
        data[split] = items
        stats[split] = dict(limpieza=s, **describe(items))
        print(split, json.dumps(stats[split]["limpieza"]), "validas:", len(items))

    rng = random.Random(SEED)
    pool = sorted(data["train"], key=lambda i: i["img"].name)
    rng.shuffle(pool)
    chosen = pool[: max(SIZES)]
    vpool = sorted(data["val"], key=lambda i: i["img"].name)
    random.Random(SEED).shuffle(vpool)
    val = vpool[: a.val_size]

    write_split(chosen, out, "train")
    write_split(val, out, "val")
    write_split(data["test"], out, "test")
    for n in SIZES:
        lst = [str((out / "images" / "train" / i["img"].name).resolve()) for i in chosen[:n]]
        (out / f"train_{n}.txt").write_text("\n".join(lst) + "\n")
        (out / f"drones_{n}.yaml").write_text(
            f"path: {out.resolve()}\ntrain: train_{n}.txt\nval: images/val\ntest: images/test\nnames:\n  0: drone\n"
        )
        stats[f"train_{n}"] = describe(chosen[:n])
    stats["val_usado"] = describe(val)
    stats["config"] = dict(semilla=SEED, tamanos=SIZES, val_size=len(val), test_size=len(data["test"]))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print("Listo:", out, "| train", [len(chosen[:n]) for n in SIZES], "| val", len(val), "| test", len(data["test"]))


if __name__ == "__main__":
    main()
