# SkyWatch: detección de drones con YOLO few-shot y reweighting

Proyecto final de Visión por Computadora (Facultad de Ciencias, UNAM, semestre 2027-1).
Aldair Coronel Ruiz.

Entrené tres versiones de YOLO con la arquitectura few-shot con reweighting (YOLOv5, YOLOv8 y YOLO11, escala nano) para detectar drones con 100, 200 y 300 imágenes de DUT Anti-UAV: 9 modelos en total.

## Contenido

| Ruta | Qué contiene |
| --- | --- |
| `yamls/` | YAML base y YAML few-shot de cada versión. Los de YOLO11 son los del profesor; los few-shot de YOLOv5 y YOLOv8 los construí con el mismo esquema. |
| `pesos_base/` | Pesos de los modelos base extendidos, entrenados en COCO (proporcionados en el curso). |
| `scripts/prepare_data.py` | Descarga DUT Anti-UAV, convierte las anotaciones de Pascal VOC a YOLO y arma los subconjuntos de 100, 200 y 300 imágenes. |
| `scripts/train_all.py` | Entrena los 9 modelos en dos fases: 40 épocas con la red base congelada y 10 con todo descongelado. |
| `scripts/evaluate.py` | Evalúa en el conjunto de prueba, mide FPS y compara contra los modelos base. |
| `scripts/extras.py` | Experimentos adicionales con 300 imágenes: ajuste fino sin rama, few-shot a 1280 px, recall por tamaño del dron y FPS en CPU. |
| `SkyWatch_fewshot_colab.ipynb` | Notebook de Colab que ejecuta todo el flujo. |
| `resultados/` | Métricas en el conjunto de prueba, curvas de validación por época, estadísticas de la base de datos y gráficas. |

## Reproducir

```bash
pip install ultralytics==8.4.228 gdown
python scripts/prepare_data.py --raw raw --out data --download
python scripts/train_all.py --data data --runs runs
python scripts/evaluate.py --data data --runs runs --out resultados
```

## Esquema few-shot

El YAML few-shot conserva la red base, comenta el `Detect` original y agrega una rama de convoluciones que parte de la imagen (capa `Identity`) y se concatena con las salidas P3, P4 y P5 del cuello. El `Detect` nuevo lee de esa rama. Durante las primeras 40 épocas la red base queda congelada con `freeze`.

| Versión | Salidas P3, P4, P5 | Rama nueva | Entradas de `Detect` | `freeze` |
| --- | --- | --- | --- | --- |
| YOLOv5 | 18, 21, 24 | 25 a 33 | 29, 31, 33 | 24 |
| YOLOv8 | 16, 19, 22 | 23 a 31 | 27, 29, 31 | 22 |
| YOLO11 | 17, 20, 23 | 24 a 32 | 28, 30, 32 | 23 |

## Resultados en el conjunto de prueba

| Modelo | Imágenes | Precisión | Recall | mAP50 | mAP50-95 | FPS (T4) |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv5 | 100 | 0.379 | 0.262 | 0.215 | 0.084 | 111 |
| YOLOv5 | 200 | 0.701 | 0.435 | 0.457 | 0.182 | 109 |
| YOLOv5 | 300 | 0.732 | 0.458 | 0.494 | 0.219 | 109 |
| YOLOv8 | 100 | 0.386 | 0.233 | 0.193 | 0.076 | 116 |
| YOLOv8 | 200 | 0.687 | 0.417 | 0.435 | 0.177 | 117 |
| YOLOv8 | 300 | 0.751 | 0.497 | 0.535 | 0.233 | 111 |
| YOLO11 | 100 | 0.589 | 0.270 | 0.281 | 0.107 | 91 |
| YOLO11 | 200 | 0.716 | 0.465 | 0.495 | 0.204 | 91 |
| YOLO11 | 300 | 0.755 | 0.502 | 0.544 | 0.240 | 91 |

FPS de punta a punta con una imagen a la vez a 640×640.

## Experimentos adicionales con 300 imágenes

| Modelo | Variante | Recall | mAP50 | mAP50-95 | FPS (T4) | FPS (CPU) |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv5 | Few-shot 640 px | 0.458 | 0.494 | 0.219 | 109 | 26 |
| YOLOv5 | Sin rama 640 px | 0.639 | 0.713 | 0.400 | 115 | 29 |
| YOLOv5 | Few-shot 1280 px | 0.590 | 0.676 | 0.328 | 82 | 11 |
| YOLOv8 | Few-shot 640 px | 0.498 | 0.535 | 0.233 | 120 | 27 |
| YOLOv8 | Sin rama 640 px | 0.636 | 0.728 | 0.406 | 125 | 30 |
| YOLOv8 | Few-shot 1280 px | 0.650 | 0.743 | 0.369 | 81 | 11 |
| YOLO11 | Few-shot 640 px | 0.502 | 0.543 | 0.240 | 93 | 23 |
| YOLO11 | Sin rama 640 px | 0.598 | 0.694 | 0.402 | 92 | 27 |
| YOLO11 | Few-shot 1280 px | 0.676 | 0.755 | 0.381 | 74 | 9 |

"Sin rama" es el YAML base ajustado con las mismas 300 imágenes. Los datos por dron y las curvas están en `resultados/extras/`.
