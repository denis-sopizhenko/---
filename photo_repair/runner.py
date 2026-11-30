"""Пакетний запуск пайплайнів: шум -> стадії -> метрики -> CSV/JSON + зображення."""
import csv
import json
import os

from .imageio_utils import ImageLoadError, load_image, save_image
from .methods import to_gray
from .metrics import image_stats, mse, psnr, ssim
from .noise import apply_noise
from .pipelines import run_pipeline, validate_pipeline

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ["image", "scenario", "pipeline", "stage", "method", "category",
          "mse", "psnr", "ssim", "mean", "std", "entropy", "time_ms"]


def load_config(path):
    """Читає JSON-конфігурацію та перевіряє всі пайплайни."""
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    for pid, spec in config.get("pipelines", {}).items():
        try:
            validate_pipeline(spec["stages"])
        except ValueError as exc:
            raise ValueError(f"пайплайн {pid}: {exc}") from exc
    return config


def list_images(path):
    """Повертає відсортований список файлів-зображень (файл або тека)."""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        return []
    names = sorted(os.listdir(path))
    return [os.path.join(path, n) for n in names
            if os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS]


def _metric_row(base, reference_gray, output):
    out_gray = to_gray(output)
    row = dict(base)
    row.update(mse=mse(reference_gray, out_gray),
               psnr=psnr(reference_gray, out_gray),
               ssim=ssim(reference_gray, out_gray))
    row.update(image_stats(output))
    return row


def _summarize(rows):
    """Середні значення метрик за (сценарій, пайплайн, стадія)."""
    groups = {}
    for row in rows:
        key = (row["scenario"], row["pipeline"], row["stage"], row["method"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (scenario, pipeline, stage, method), items in sorted(groups.items()):
        count = len(items)
        summary.append({
            "scenario": scenario, "pipeline": pipeline, "stage": stage,
            "method": method, "images": count,
            "mean_mse": sum(r["mse"] for r in items) / count,
            "mean_psnr": sum(r["psnr"] for r in items) / count,
            "mean_ssim": sum(r["ssim"] for r in items) / count,
        })
    return summary


def run_batch(config, input_path, output_dir, pipeline_ids=None,
              scenario_names=None, log=print):
    """Обробляє всі зображення; повертає словник зі статистикою та рядками метрик."""
    pipelines = config["pipelines"]
    ids = [str(p) for p in (pipeline_ids or pipelines.keys())]
    for pid in ids:
        if pid not in pipelines:
            raise ValueError(f"пайплайн {pid} відсутній у конфігурації")
    scenarios = [s for s in config.get("noise_scenarios", [{"name": "clean", "type": "none"}])
                 if not scenario_names or s["name"] in scenario_names]
    files = list_images(input_path)
    if not files:
        raise FileNotFoundError(f"у «{input_path}» немає зображень")

    rows, skipped, processed = [], [], 0
    for path in files:
        name = os.path.basename(path)
        try:
            image = load_image(path)
        except ImageLoadError as exc:
            log(f"[пропущено] {name}: {exc}")
            skipped.append({"file": name, "reason": str(exc)})
            continue
        processed += 1
        reference = to_gray(image)
        folder = name.replace(".", "_")
        for scenario in scenarios:
            noisy = apply_noise(image, scenario)
            base_dir = os.path.join(output_dir, scenario["name"], folder)
            save_image(os.path.join(base_dir, "reference.png"), image)
            save_image(os.path.join(base_dir, "00_input.png"), noisy)
            rows.append(_metric_row(
                {"image": name, "scenario": scenario["name"], "pipeline": "-",
                 "stage": 0, "method": "input", "category": "-", "time_ms": 0.0},
                reference, noisy))
            for pid in ids:
                stages = pipelines[pid]["stages"]
                for index, (method, category, out, ms) in enumerate(
                        run_pipeline(noisy, stages), start=1):
                    save_image(os.path.join(base_dir, f"pipeline_{pid}",
                                            f"{index:02d}_{method}.png"), out)
                    rows.append(_metric_row(
                        {"image": name, "scenario": scenario["name"],
                         "pipeline": pid, "stage": index, "method": method,
                         "category": category, "time_ms": round(ms, 3)},
                        reference, out))
        log(f"[готово] {name}")

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "metrics.csv"), "w",
              encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    result = {"processed": processed, "skipped": skipped,
              "summary": _summarize(rows), "rows": rows}
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result
