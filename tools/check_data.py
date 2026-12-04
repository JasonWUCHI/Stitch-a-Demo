"""Sanity-check a downloaded data folder before training / testing.

python tools/check_data.py --data_root data [--splits train,val,test] [--num_vids 200]
"""
import os
import sys
import random
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stitch_a_demo.data import MIXED_SUMMARY_FILES, flatten_keys, load_json, load_pickle  # noqa: E402
from stitch_a_demo.paths import add_data_args, resolve_paths  # noqa: E402

SPLIT_FILES = {
    "train": ["train_keys.json", "train_same_task_vids.json", "train_neg_steps.pkl"],
    "val": ["val_keys.json", "val_same_task_vids.json", "val_neg_steps.pkl"],
    "test": ["parsed_final_dataset.json", "test_ed_hard_combinations.pkl", "test_neg_steps.pkl"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--num_vids", type=int, default=200, help="videos sampled per split to check features")
    args = resolve_paths(add_data_args(parser).parse_args())
    ok = True

    def check(path):
        nonlocal ok
        exists = os.path.exists(path)
        ok &= exists
        print("  [%s] %s" % ("ok" if exists else "MISSING", path))
        return exists

    print("files:")
    check(os.path.join(args.data_root, "parsed_summary.json"))
    for split in args.splits.split(","):
        for name in SPLIT_FILES[split]:
            check(os.path.join(args.data_root, split, name))
        if split in ["train", "val"]:
            for name in MIXED_SUMMARY_FILES:
                check(os.path.join(args.mixed_summary_dir, name))
            if args.boundary == "DropDTW":
                check(os.path.join(args.boundary_dir, "dropdtw15_%s_boundary.pkl" % split))
    check(args.visual_dir)
    check(args.text_dir)
    if not ok:
        print("\nfix the missing files first (see README)")
        sys.exit(1)

    summary = load_json(os.path.join(args.data_root, "parsed_summary.json"))
    for split in args.splits.split(","):
        # text features are needed for the videos the descriptions come from, visual features for every clip
        if split == "test":
            text_vids = set()
            for sample in load_json(os.path.join(args.data_root, "test", "parsed_final_dataset.json")).values():
                text_vids |= {s["Vid"] for s in sample}
            vids = set(text_vids)
            for combos in load_pickle(os.path.join(args.data_root, "test", "test_ed_hard_combinations.pkl")).values():
                vids |= {v for c in combos for v, _ in c}
            vids = sorted(vids)
        else:
            _, key_vids = flatten_keys(load_json(os.path.join(args.data_root, split, "%s_keys.json" % split)))
            vids = sorted({v for vs in key_vids for v in vs})
            text_vids = set(vids)
        sample = random.Random(0).sample(vids, min(args.num_vids, len(vids)))
        missing, bad = 0, 0
        for vid in sample:
            vpath, tpath = os.path.join(args.visual_dir, vid + ".pth.tar"), os.path.join(args.text_dir, vid + ".pth.tar")
            need_text = vid in text_vids
            if vid not in summary or not os.path.exists(vpath) or (need_text and not os.path.exists(tpath)):
                missing += 1
                continue
            v = torch.load(vpath, map_location="cpu")
            if v.dim() != 2 or v.shape[1] != 768:
                bad += 1
            elif need_text:
                t = torch.load(tpath, map_location="cpu")
                if t.dim() != 2 or t.shape[1] != 768 or t.shape[0] < len(summary[vid]["steps"]):
                    bad += 1
        print("%s: %d videos, checked %d: %d missing, %d with unexpected shapes" % (split, len(vids), len(sample), missing, bad))
        ok &= missing == 0 and bad == 0
    print("\nall good" if ok else "\nsome checks failed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
