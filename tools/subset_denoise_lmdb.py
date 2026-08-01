
import argparse
import os
import os.path as osp
import random
import shutil
from pathlib import Path

import lmdb
from tqdm import tqdm


def read_meta(lmdb_dir):
    meta_path = Path(lmdb_dir) / "meta_info.txt"
    items = []
    with meta_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name = line.split()[0]
            key = name.rsplit(".", 1)[0]
            items.append((key, line))
    return items


def copy_lmdb_subset(src_lmdb, dst_lmdb, selected_keys, meta_by_key, commit_interval=1000):
    src_lmdb = Path(src_lmdb)
    dst_lmdb = Path(dst_lmdb)
    if dst_lmdb.exists():
        raise FileExistsError(f"Destination exists: {dst_lmdb}")
    dst_lmdb.parent.mkdir(parents=True, exist_ok=True)

    # Use a generous map_size. LMDB does not need to fill it physically on normal Linux filesystems.
    src_data = src_lmdb / "data.mdb"
    src_size = src_data.stat().st_size if src_data.exists() else 1024**4
    map_size = max(16 * 1024**3, src_size)

    src_env = lmdb.open(str(src_lmdb), readonly=True, lock=False, readahead=False, max_readers=1)
    dst_env = lmdb.open(str(dst_lmdb), map_size=map_size)

    meta_lines = []
    missing = []
    txn_w = dst_env.begin(write=True)
    with src_env.begin(write=False) as txn_r:
        for i, key in enumerate(tqdm(selected_keys, desc=f"copy {dst_lmdb.name}"), 1):
            value = txn_r.get(key.encode("ascii"))
            if value is None:
                missing.append(key)
                continue
            txn_w.put(key.encode("ascii"), value)
            meta_lines.append(meta_by_key[key])
            if i % commit_interval == 0:
                txn_w.commit()
                txn_w = dst_env.begin(write=True)
    txn_w.commit()
    src_env.close()
    dst_env.close()

    if missing:
        shutil.rmtree(dst_lmdb, ignore_errors=True)
        raise RuntimeError(f"Missing {len(missing)} keys in {src_lmdb}, examples: {missing[:5]}")

    with (dst_lmdb / "meta_info.txt").open("w") as f:
        for line in meta_lines:
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-lq", default="datasets/denoising/train/noisy_crops.lmdb")
    parser.add_argument("--src-gt", default="datasets/denoising/train/gt_crops.lmdb")
    parser.add_argument("--dst-root", default="datasets/denoising/train_gopro_size")
    parser.add_argument("--num", type=int, default=16824)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lq_items = read_meta(args.src_lq)
    gt_items = read_meta(args.src_gt)
    lq_keys = [k for k, _ in lq_items]
    gt_keys = [k for k, _ in gt_items]
    if set(lq_keys) != set(gt_keys):
        raise RuntimeError("LQ/GT key sets differ")
    if args.num > len(lq_keys):
        raise RuntimeError(f"num={args.num} > available={len(lq_keys)}")

    keys = sorted(lq_keys)
    rng = random.Random(args.seed)
    selected = sorted(rng.sample(keys, args.num))

    dst_root = Path(args.dst_root)
    if dst_root.exists():
        raise FileExistsError(f"Destination root exists: {dst_root}")
    dst_root.mkdir(parents=True, exist_ok=False)

    with (dst_root / "selected_keys.txt").open("w") as f:
        for key in selected:
            f.write(key + "\n")

    lq_meta = dict(lq_items)
    gt_meta = dict(gt_items)
    copy_lmdb_subset(args.src_lq, dst_root / "noisy_crops.lmdb", selected, lq_meta)
    copy_lmdb_subset(args.src_gt, dst_root / "gt_crops.lmdb", selected, gt_meta)

    print(f"Done. selected={len(selected)} dst={dst_root}")


if __name__ == "__main__":
    main()
