"""Generate deterministic Turkish sentiment probes; never training data."""

import argparse
import csv
import random
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIELDNAMES = ("id", "text", "label", "pair_id", "tag")
# Each tuple contains a positive sentence and its single-word/suffix contrast.
# In irony probes, the negative context reverses the opening praise.
PAIRS = {
    "negation": (
        ("Bu filmi beğendim.", "Bu filmi beğenmedim."),
        ("Bu hizmet iyi.", "Bu hizmet iyi değil."),
        ("Bu deneyimi sevdim.", "Bu deneyimi sevmedim."),
        ("Bu ürünü öneririm.", "Bu ürünü önermem."),
        ("Yemekten hoşlandım.", "Yemekten hoşlanmadım."),
        ("Bu fiyatı uygun buldum.", "Bu fiyatı uygun bulmadım."),
    ),
    "irony": (
        (
            "Harika, siparişim yine eksiksiz geldi!",
            "Harika, siparişim yine eksik geldi!",
        ),
        (
            "Ne güzel, uygulama yine sorunsuz çalışıyor!",
            "Ne güzel, uygulama yine hatalı çalışıyor!",
        ),
        (
            "Muhteşem, kargo yine sağlam gelmiş!",
            "Muhteşem, kargo yine hasarlı gelmiş!",
        ),
        (
            "Harika, destek ekibi yine çözüm sunmuş!",
            "Harika, destek ekibi yine bahane sunmuş!",
        ),
        (
            "Bravo, restoran yine sıcak yemek göndermiş!",
            "Bravo, restoran yine soğuk yemek göndermiş!",
        ),
        (
            "Süper, aboneliğim yine indirimle yenilenmiş!",
            "Süper, aboneliğim yine zamla yenilenmiş!",
        ),
    ),
    "agglutination": (
        (
            "Bu uygulamayı kişiselleştirebiliyorum.",
            "Bu uygulamayı kişiselleştiremiyorum.",
        ),
        ("Bu cihazı kullanabiliyorum.", "Bu cihazı kullanamıyorum."),
        ("Menüleri özelleştirebiliyorum.", "Menüleri özelleştiremiyorum."),
        ("Dosyalarımı kurtarabildim.", "Dosyalarımı kurtaramadım."),
        ("Siparişimi değiştirebiliyorum.", "Siparişimi değiştiremiyorum."),
        (
            "Fotoğraflarımı yedekleyebildim.",
            "Fotoğraflarımı yedekleyemedim.",
        ),
    ),
}


def read_settings(config_path):
    """Read and validate the synthetic-data section before writing any output."""
    with Path(config_path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(
        config.get("synthetic_data"), dict
    ):
        raise ValueError("Config must contain a synthetic_data mapping.")
    settings = config["synthetic_data"]
    for key in ("min_rows", "max_rows", "min_pairs", "seed"):
        if type(settings.get(key)) is not int:
            raise ValueError(f"synthetic_data.{key} must be an integer.")
    if not 30 <= settings["min_rows"] <= settings["max_rows"] <= 50:
        raise ValueError("Row bounds must satisfy 30 <= min_rows <= max_rows <= 50.")
    if settings["min_pairs"] < 15:
        raise ValueError("synthetic_data.min_pairs must be at least 15.")
    tags = settings.get("tags")
    if not isinstance(tags, list) or sorted(tags) != sorted(PAIRS):
        raise ValueError("Tags must be negation, irony, and agglutination exactly once.")
    if not isinstance(settings.get("path"), str) or not settings["path"].strip():
        raise ValueError("synthetic_data.path must be a nonempty string.")
    return settings


def build_rows(settings):
    """Select whole pairs in round-robin order to keep all tags balanced."""
    pair_count = max(settings["min_pairs"], (settings["min_rows"] + 1) // 2)
    if pair_count > sum(map(len, PAIRS.values())):
        raise ValueError("The requested pair count exceeds the curated pair inventory.")
    if pair_count * 2 > settings["max_rows"]:
        raise ValueError("The requested complete pairs exceed max_rows.")

    rng = random.Random(settings["seed"])
    pools = {tag: list(PAIRS[tag]) for tag in settings["tags"]}
    for pool in pools.values():
        rng.shuffle(pool)

    selected = []
    while len(selected) < pair_count:
        for tag, pool in pools.items():
            if pool and len(selected) < pair_count:
                selected.append((tag, pool.pop()))
    rng.shuffle(selected)

    rows = []
    for number, (tag, (positive, negative)) in enumerate(selected, start=1):
        for label, text in ((1, positive), (0, negative)):
            rows.append(
                {
                    "id": f"s{len(rows) + 1:03d}",
                    "text": text,
                    "label": label,
                    "pair_id": f"p{number:03d}",
                    "tag": tag,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    args = parser.parse_args()
    settings = read_settings(args.config)
    rows = build_rows(settings)
    output_path = Path(settings["path"])
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic probes to {output_path}")


if __name__ == "__main__":
    main()
