"""Experimentos adicionales con 300 imagenes de entrenamiento.

1. Ajuste fino sin rama: el YAML base (sin few-shot) entrenado con las mismas imagenes y el mismo
   esquema de dos fases, para aislar el aporte de la rama.
2. Few-shot a 1280 px: los mismos YAML few-shot entrenados y evaluados al doble de resolucion.
3. Recall por tamano del dron, curvas precision-recall, FPS en CPU y recortes con predicciones.

Uso: python extras.py --data /content/data --runs /content/runs --out /content/extras
"""
import argparse, csv, json, shutil, time
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO
from train_all import FREEZE, best_fitness
from evaluate import fps, iou_one_many

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ["yolov5", "yolov8", "yolo11"]
N = 300


def train_two_phase(name, yaml_path, weights, dyaml, runs, freeze, imgsz, batch, ea, eb, device):
    """Mismo esquema que train_all.py: fase A congelada y fase B descongelada."""
    done = runs / name / "final.json"
    if done.exists():
        print(f"[saltada] {name} ya termino")
        return
    t0 = time.time()
    common = dict(imgsz=imgsz, batch=batch, seed=0, deterministic=True, workers=2, device=device, cache=True,
                  patience=1000, exist_ok=True, project=str(runs), verbose=False)
    ra, rb = runs / f"{name}_A", runs / f"{name}_B"
    if not (ra / "A_ok").exists():
        YOLO(str(yaml_path)).train(data=dyaml, pretrained=str(weights), epochs=ea, freeze=freeze, name=f"{name}_A", **common)
        (ra / "A_ok").write_text("ok")
    YOLO(str(ra / "weights" / "last.pt")).train(data=dyaml, epochs=eb, freeze=None, optimizer="AdamW", lr0=2e-4, lrf=0.1,
                                                warmup_epochs=0, mosaic=0.0, name=f"{name}_B", **common)
    fa, fb = best_fitness(ra), best_fitness(rb)
    pick = "B" if fb >= fa else "A"
    (runs / name).mkdir(exist_ok=True)
    shutil.copy2((rb if pick == "B" else ra) / "weights" / "best.pt", runs / name / "best.pt")
    done.write_text(json.dumps(dict(nombre=name, fitness_val_A=fa, fitness_val_B=fb, fase_elegida=pick,
                                    minutos=round((time.time() - t0) / 60, 2)), indent=2))
    print(f"[listo] {name}: fase elegida {pick}, {round((time.time()-t0)/60,1)} min")


def gt_boxes(lab: Path, w, h):
    out = []
    for line in lab.read_text().split("\n"):
        if line.strip():
            _, cx, cy, bw, bh = map(float, line.split())
            out.append(np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--hires", type=int, default=1280)
    ap.add_argument("--batch-hires", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-test", type=int, default=0)
    a = ap.parse_args()
    data, runs, out = Path(a.data), Path(a.runs), Path(a.out)
    (out / "cualitativo").mkdir(parents=True, exist_ok=True)
    ea, eb = (1, 1) if a.smoke else (40, 10)
    dyaml = str(data / f"drones_{N}.yaml")

    # 1 y 2: entrenamientos adicionales
    for v in VERSIONS:
        w = ROOT / "pesos_base" / f"{v}Extended_best.pt"
        train_two_phase(f"{v}_sinrama_{N}", ROOT / "yamls" / f"{v}Extended.yaml", w, dyaml, runs, FREEZE[v], 640, 16, ea, eb, a.device)
        train_two_phase(f"{v}_fs_{N}_{a.hires}", ROOT / "yamls" / f"{v}ExtendedFewShot.yaml", w, dyaml, runs, FREEZE[v],
                        a.hires, a.batch_hires, ea, eb, a.device)

    # 3: evaluacion
    test_imgs = sorted((data / "images" / "test").iterdir())
    if a.max_test:
        test_imgs = test_imgs[: a.max_test]
    labels = data / "labels" / "test"
    fps_imgs = [cv2.imread(str(p)) for p in test_imgs[:: max(1, len(test_imgs) // 200)][:200]]
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    modelos = []
    for v in VERSIONS:
        modelos += [(v, "few-shot 640", runs / f"{v}_fs_{N}" / "best.pt", 640),
                    (v, "sin rama 640", runs / f"{v}_sinrama_{N}" / "best.pt", 640),
                    (v, f"few-shot {a.hires}", runs / f"{v}_fs_{N}_{a.hires}" / "best.pt", a.hires)]
    rows, per_gt, pr = [], [], []
    ejemplos = test_imgs[:: max(1, len(test_imgs) // 12)][:12]
    for v, variante, w, imgsz in modelos:
        if not w.exists():
            print("[falta]", w)
            continue
        m = YOLO(str(w))
        r = m.val(data=dyaml, split="test", imgsz=imgsz, batch=16, device=a.device, project=str(out / "val"),
                  name=f"{v}_{variante}".replace(" ", "_"), exist_ok=True, verbose=False, plots=False)
        p, rc = float(r.box.mp), float(r.box.mr)
        row = dict(modelo=v, variante=variante, imgsz=imgsz, precision=round(p, 4), recall=round(rc, 4),
                   f1=round(2 * p * rc / (p + rc + 1e-9), 4), mAP50=round(float(r.box.map50), 4),
                   mAP50_95=round(float(r.box.map), 4),
                   parametros_M=round(sum(x.numel() for x in m.model.parameters()) / 1e6, 2), hardware=hw)
        g = fps(m, fps_imgs, imgsz, a.device)
        row.update(fps_gpu_inferencia=g["fps_inferencia"], fps_gpu_total=g["fps_total"])
        c = fps(m, fps_imgs[:40], imgsz, "cpu")
        row.update(fps_cpu_inferencia=c["fps_inferencia"], fps_cpu_total=c["fps_total"])
        rows.append(row)
        print(row)
        try:  # curva precision-recall a IoU 0.5
            px, py = np.asarray(r.box.px), np.asarray(r.box.prec_values)[0]
            for x, y in zip(px[::10], py[::10]):
                pr.append(dict(modelo=v, variante=variante, recall=round(float(x), 4), precision=round(float(y), 4)))
        except Exception as e:
            print("sin curva PR:", e)
        # recall por tamano: cada dron real, su tamano a 640 px y si fue detectado (conf >= 0.25, IoU >= 0.5)
        for pth in test_imgs:
            res = m.predict(str(pth), imgsz=imgsz, conf=0.25, device=a.device, verbose=False)[0]
            h, wd = res.orig_shape
            B = res.boxes.xyxy.cpu().numpy()
            gts = gt_boxes(labels / (pth.stem + ".txt"), wd, h)
            for gbox in gts:
                i = iou_one_many(gbox, B)
                lado = float(((gbox[2] - gbox[0]) * (gbox[3] - gbox[1])) ** 0.5 * 640 / max(wd, h))
                per_gt.append(dict(modelo=v, variante=variante, lado_640=round(lado, 2), detectado=int(len(i) > 0 and i.max() >= 0.5)))
            if pth in ejemplos and gts:  # recorte alrededor del primer dron con cajas reales (verde) y predichas (azul)
                im = cv2.imread(str(pth))
                gx, gy = int((gts[0][0] + gts[0][2]) / 2), int((gts[0][1] + gts[0][3]) / 2)
                s = 160
                x0, y0 = max(0, min(wd - 2 * s, gx - s)), max(0, min(h - 2 * s, gy - s))
                for gbox in gts:
                    cv2.rectangle(im, (int(gbox[0]), int(gbox[1])), (int(gbox[2]), int(gbox[3])), (0, 200, 0), 2)
                for b, cf in zip(B, res.boxes.conf.cpu().numpy()):
                    cv2.rectangle(im, (int(b[0]) - 3, int(b[1]) - 3), (int(b[2]) + 3, int(b[3]) + 3), (255, 80, 0), 2)
                    cv2.putText(im, f"{cf:.2f}", (int(b[0]), max(12, int(b[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 2)
                cv2.imwrite(str(out / "cualitativo" / f"{pth.stem}__{v}__{variante.replace(' ', '_')}.jpg"), im[y0:y0 + 2 * s, x0:x0 + 2 * s])

    # tamanos de las cajas por particion (lado a 640 px), para el histograma
    sizes = []
    for split, lst in (("train_300", [Path(x) for x in (data / "train_300.txt").read_text().split()]),
                       ("val", sorted((data / "images" / "val").iterdir())), ("test", test_imgs)):
        for pth in lst:
            im = cv2.imread(str(pth))
            if im is None:
                continue
            h, wd = im.shape[:2]
            lab = data / "labels" / pth.parent.name / (pth.stem + ".txt")
            for gbox in gt_boxes(lab, wd, h):
                sizes.append(dict(particion=split, lado_640=round(float(((gbox[2] - gbox[0]) * (gbox[3] - gbox[1])) ** 0.5 * 640 / max(wd, h)), 2)))

    curvas = []
    for v in VERSIONS:
        for suf, variante in ((f"sinrama_{N}", "sin rama 640"), (f"fs_{N}_{a.hires}", f"few-shot {a.hires}")):
            ep = 0
            for ph in ("A", "B"):
                c = runs / f"{v}_{suf}_{ph}" / "results.csv"
                if c.exists():
                    for rr in csv.DictReader(open(c)):
                        rr = {k.strip(): x for k, x in rr.items()}
                        ep += 1
                        curvas.append(dict(modelo=v, variante=variante, fase=ph, epoca=ep, mAP50=rr["metrics/mAP50(B)"],
                                           mAP50_95=rr["metrics/mAP50-95(B)"]))
    finales = [json.loads(f.read_text()) for f in sorted(runs.glob("*/final.json")) if "sinrama" in f.parent.name or f.parent.name.endswith(str(a.hires))]
    for fn, rr in (("extras_test.csv", rows), ("recall_por_dron.csv", per_gt), ("curvas_pr.csv", pr),
                   ("tamanos_cajas.csv", sizes), ("extras_curvas.csv", curvas), ("extras_finales.csv", finales)):
        if rr:
            with open(out / fn, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
                wr.writeheader()
                wr.writerows(rr)
    print("Extras en", out)


if __name__ == "__main__":
    main()
