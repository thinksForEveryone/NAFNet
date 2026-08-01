import shutil
from pathlib import Path

import lmdb
from PIL import Image


ROOT = Path("/home/cht/NAFNet/NAFNetMain/datasets/LowLight/test")


def image_shape(path):
    with Image.open(path) as img:
        width, height = img.size
        channels = len(img.getbands())
    return height, width, channels


def make_lmdb(img_dir, lmdb_dir):
    img_dir = Path(img_dir)
    lmdb_dir = Path(lmdb_dir)
    if lmdb_dir.exists():
        shutil.rmtree(lmdb_dir)

    img_paths = sorted(img_dir.glob("*.png"))
    if not img_paths:
        raise RuntimeError(f"No PNG files in {img_dir}")

    total_bytes = sum(p.stat().st_size for p in img_paths)
    map_size = max(total_bytes * 2, 1024**3)
    lmdb_dir.mkdir(parents=True, exist_ok=False)

    env = lmdb.open(str(lmdb_dir), map_size=map_size, subdir=True, meminit=False, map_async=True)
    meta_lines = []
    txn = env.begin(write=True)
    try:
        for idx, path in enumerate(img_paths, 1):
            key = path.stem
            txn.put(key.encode("ascii"), path.read_bytes())
            height, width, channels = image_shape(path)
            meta_lines.append(f"{key}.png ({height},{width},{channels}) 3\n")
            if idx % 1000 == 0:
                txn.commit()
                txn = env.begin(write=True)
                print(f"{img_dir.name}: {idx}/{len(img_paths)}", flush=True)
        txn.commit()
        env.sync()
    finally:
        env.close()

    (lmdb_dir / "meta_info.txt").write_text("".join(meta_lines), encoding="utf-8")
    print(f"created {lmdb_dir} images={len(img_paths)} size={total_bytes}", flush=True)


def main():
    make_lmdb(ROOT / "lowlight", ROOT / "lowlight.lmdb")
    make_lmdb(ROOT / "gt", ROOT / "gt.lmdb")
    print("LOWLIGHT_TEST_LMDB_DONE", flush=True)


if __name__ == "__main__":
    main()
