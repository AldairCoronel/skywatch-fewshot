"""Entrena los 9 modelos few-shot (3 versiones x 100/200/300 imagenes).

Cada corrida tiene dos fases, 50 epocas en total:
  Fase A (40 epocas): comando del profesor. Se parte de los pesos base Extended y se congela
          la red base (freeze=N); solo aprenden la rama few-shot y el Detect.
  Fase B (10 epocas): se descongela todo y se afina con tasa de aprendizaje baja.
Se puede interrumpir y volver a correr: las corridas terminadas se saltan.

Uso: python train_all.py --data /content/data --runs /content/runs [--versions yolo11 yolov8] [--smoke]
"""
import argparse, csv, json, shutil, time
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
FREEZE = {"yolo11": 23, "yolov8": 22, "yolov5": 24}  # mismo criterio que freeze=23 del profesor en YOLO11
SIZES = (100, 200, 300)


def best_fitness(run: Path):
    """Mejor (0.1*mAP50 + 0.9*mAP50-95) de validacion en results.csv, el criterio con que Ultralytics elige best.pt."""
    rows = list(csv.DictReader(open(run / "results.csv")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    return max(0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--versions", nargs="+", default=["yolo11", "yolov8", "yolov5"])
    ap.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    ap.add_argument("--epochs-a", type=int, default=40)
    ap.add_argument("--epochs-b", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="prueba rapida: 1 epoca por fase")
    a = ap.parse_args()
    if a.smoke:
        a.epochs_a, a.epochs_b = 1, 1
    data, runs = Path(a.data), Path(a.runs)
    runs.mkdir(parents=True, exist_ok=True)
    common = dict(imgsz=a.imgsz, batch=a.batch, seed=0, deterministic=True, workers=a.workers,
                  device=a.device, cache=True, patience=1000, exist_ok=True, project=str(runs), verbose=False)

    for v in a.versions:
        for n in a.sizes:
            name = f"{v}_fs_{n}"
            done = runs / name / "final.json"
            if done.exists():
                print(f"[saltada] {name} ya termino")
                continue
            t0 = time.time()
            dyaml = str(data / f"drones_{n}.yaml")
            # Fase A: red base congelada
            ra = runs / f"{name}_A"
            if not (ra / "weights" / "last.pt").exists() or not (ra / "A_ok").exists():
                m = YOLO(str(ROOT / "yamls" / f"{v}ExtendedFewShot.yaml"))
                m.train(data=dyaml, pretrained=str(ROOT / "pesos_base" / f"{v}Extended_best.pt"),
                        epochs=a.epochs_a, freeze=FREEZE[v], name=f"{name}_A", **common)
                (ra / "A_ok").write_text("ok")
            # Fase B: todo descongelado, tasa de aprendizaje baja, sin mosaic
            rb = runs / f"{name}_B"
            m = YOLO(str(ra / "weights" / "last.pt"))
            m.train(data=dyaml, epochs=a.epochs_b, freeze=None, optimizer="AdamW", lr0=2e-4, lrf=0.1,
                    warmup_epochs=0, mosaic=0.0, name=f"{name}_B", **common)
            fa, fb = best_fitness(ra), best_fitness(rb)
            pick = "B" if fb >= fa else "A"
            out = runs / name
            out.mkdir(exist_ok=True)
            shutil.copy2((rb if pick == "B" else ra) / "weights" / "best.pt", out / "best.pt")
            done.write_text(json.dumps(dict(version=v, imagenes=n, fitness_val_A=fa, fitness_val_B=fb,
                                            fase_elegida=pick, epocas_A=a.epochs_a, epocas_B=a.epochs_b,
                                            minutos=round((time.time() - t0) / 60, 2)), indent=2))
            print(f"[listo] {name}: fase elegida {pick}, {round((time.time()-t0)/60,1)} min")


if __name__ == "__main__":
    main()
