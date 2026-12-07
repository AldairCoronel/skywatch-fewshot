"""Evalua los 9 modelos few-shot y los 3 modelos base en el conjunto de test.

Salidas en --out:
  resultados_test.csv  precision, recall, F1, mAP50, mAP50-95, FPS, parametros y tamano por modelo
  base_en_test.csv     que hace el modelo base (COCO, sin clase dron) sobre las mismas imagenes
  curvas.csv           metricas de validacion por epoca (fases A y B concatenadas)
  figuras/             curvas PR, matrices de confusion y ejemplos de prediccion de cada modelo

Uso: python evaluate.py --data /content/data --runs /content/runs --out /content/resultados
"""
import argparse, csv, json, shutil, time
from collections import Counter
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ["yolov5", "yolov8", "yolo11"]
SIZES = [100, 200, 300]


def fps(model, imgs, imgsz, device):
    """FPS con batch 1: solo inferencia y de punta a punta (pre + inferencia + NMS)."""
    for im in imgs[:10]:
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
    pre = inf = post = 0.0
    for im in imgs:
        s = model.predict(im, imgsz=imgsz, device=device, verbose=False)[0].speed
        pre, inf, post = pre + s["preprocess"], inf + s["inference"], post + s["postprocess"]
    n = len(imgs)
    return dict(ms_inferencia=round(inf / n, 2), ms_total=round((pre + inf + post) / n, 2),
                fps_inferencia=round(1000 * n / inf, 1), fps_total=round(1000 * n / (pre + inf + post), 1))


def iou_one_many(b, B):
    if len(B) == 0:
        return np.zeros(0)
    x1, y1 = np.maximum(b[0], B[:, 0]), np.maximum(b[1], B[:, 1])
    x2, y2 = np.minimum(b[2], B[:, 2]), np.minimum(b[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def eval_base(model, test_imgs, labels_dir, imgsz, device):
    """El modelo base no tiene clase dron: se mide cuantos drones quedan cubiertos por alguna
    deteccion (de cualquier clase COCO, IoU>=0.5, conf>=0.25) y con que clase los confunde."""
    hit = total = ndet = 0
    cls = Counter()
    for p in test_imgs:
        r = model.predict(str(p), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        h, w = r.orig_shape
        B = r.boxes.xyxy.cpu().numpy()
        C = r.boxes.cls.cpu().numpy().astype(int)
        ndet += len(B)
        lab = labels_dir / (p.stem + ".txt")
        for line in lab.read_text().split("\n"):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            g = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            total += 1
            i = iou_one_many(g, B)
            if len(i) and i.max() >= 0.5:
                hit += 1
                cls[model.names[int(C[i.argmax()])]] += 1
    return dict(drones=total, drones_cubiertos=hit, recall_agnostico=round(hit / max(total, 1), 4),
                detecciones_por_imagen=round(ndet / len(test_imgs), 3),
                clases_asignadas="; ".join(f"{k}:{v}" for k, v in cls.most_common(5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fps-n", type=int, default=200)
    ap.add_argument("--max-test", type=int, default=0, help="solo para pruebas")
    a = ap.parse_args()
    data, runs, out = Path(a.data), Path(a.runs), Path(a.out)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    test_imgs = sorted((data / "images" / "test").iterdir())
    if a.max_test:
        test_imgs = test_imgs[: a.max_test]
    fps_imgs = [cv2.imread(str(p)) for p in test_imgs[:: max(1, len(test_imgs) // a.fps_n)][: a.fps_n]]
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    rows, curves = [], []
    for v in VERSIONS:
        for n in SIZES:
            name = f"{v}_fs_{n}"
            w = runs / name / "best.pt"
            if not w.exists():
                print("[falta]", name)
                continue
            info = json.loads((runs / name / "final.json").read_text())
            m = YOLO(str(w))
            r = m.val(data=str(data / f"drones_{n}.yaml"), split="test", imgsz=a.imgsz, batch=32, device=a.device,
                      project=str(out / "val"), name=name, exist_ok=True, verbose=False, plots=True)
            p, rc = float(r.box.mp), float(r.box.mr)
            row = dict(modelo=v, imagenes=n, precision=round(p, 4), recall=round(rc, 4),
                       f1=round(2 * p * rc / (p + rc + 1e-9), 4), mAP50=round(float(r.box.map50), 4),
                       mAP50_95=round(float(r.box.map), 4),
                       parametros_M=round(sum(x.numel() for x in m.model.parameters()) / 1e6, 2),
                       tamano_MB=round(w.stat().st_size / 1e6, 2), fase_elegida=info["fase_elegida"],
                       minutos_entrenamiento=info["minutos"], hardware=hw)
            row.update(fps(m, fps_imgs, a.imgsz, a.device))
            rows.append(row)
            print(row)
            for f in ("BoxPR_curve.png", "confusion_matrix.png", "val_batch0_pred.jpg", "val_batch0_labels.jpg"):
                s = out / "val" / name / f
                if s.exists():
                    shutil.copy2(s, out / "figuras" / f"{name}_{f}")
            ep = 0
            for ph in ("A", "B"):
                c = runs / f"{name}_{ph}" / "results.csv"
                if not c.exists():
                    continue
                for rr in csv.DictReader(open(c)):
                    rr = {k.strip(): x for k, x in rr.items()}
                    ep += 1
                    curves.append(dict(modelo=v, imagenes=n, fase=ph, epoca=ep,
                                       precision=rr["metrics/precision(B)"], recall=rr["metrics/recall(B)"],
                                       mAP50=rr["metrics/mAP50(B)"], mAP50_95=rr["metrics/mAP50-95(B)"],
                                       train_box_loss=rr["train/box_loss"], train_cls_loss=rr["train/cls_loss"],
                                       val_box_loss=rr["val/box_loss"], val_cls_loss=rr["val/cls_loss"]))

    base = []
    for v in VERSIONS:
        w = ROOT / "pesos_base" / f"{v}Extended_best.pt"
        m = YOLO(str(w))
        row = dict(modelo=v + "Extended (base, COCO)",
                   parametros_M=round(sum(x.numel() for x in m.model.parameters()) / 1e6, 2),
                   tamano_MB=round(w.stat().st_size / 1e6, 2), hardware=hw)
        row.update(eval_base(m, test_imgs, data / "labels" / "test", a.imgsz, a.device))
        row.update(fps(m, fps_imgs, a.imgsz, a.device))
        base.append(row)
        print(row)

    for fn, rr in (("resultados_test.csv", rows), ("base_en_test.csv", base), ("curvas.csv", curves)):
        if rr:
            with open(out / fn, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
                wr.writeheader()
                wr.writerows(rr)
    if (data / "stats.json").exists():
        shutil.copy2(data / "stats.json", out / "stats.json")
    print("Resultados en", out)


if __name__ == "__main__":
    main()
