import json
import random
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from stitch_a_demo.data import StitchDataset, TestDataset, collate, load_mixed_summaries
from stitch_a_demo.metrics import ranks_of_label, score_batch, step_hits, summarize
from stitch_a_demo.model import VideoClassifier, load_checkpoint
from stitch_a_demo.paths import add_data_args, build_featurizer, load_summary, resolve_paths


@torch.no_grad()
def evaluate(model, loader, device, num_modes=1):
    ranks = [[] for _ in range(num_modes)]
    hits = [[] for _ in range(num_modes)]
    predictions = {}
    for batch in tqdm(loader):
        _, scores = score_batch(model, batch, device)
        scores, labels = scores.cpu(), batch["label"]
        r = ranks_of_label(scores, labels)
        for i in range(len(labels)):
            h = step_hits(scores[i:i + 1], labels[i:i + 1], batch["history"][i:i + 1])
            m = int(batch["mode"][i])
            ranks[m].append(r[i])
            hits[m].extend(h)
            top = int(scores[i].argmax())
            predictions["%d/%s" % (m, batch["key"][i])] = {
                "rank_of_correct_demo": r[i],
                "num_candidates": int(batch["cand_mask"][i].sum()),
                "predicted_demo": [s for s in batch["history"][i][top] if s[0] != "end"],
            }
    return [summarize(ranks[m], hits[m]) if ranks[m] else None for m in range(num_modes)], predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--mode", type=str, default="correct,consistent,hard", help="val only: negative modes to evaluate")
    parser.add_argument("--max_neg_num", type=int, default=None, help="val: negatives per sample (default 49); test: cap on negatives (default all)")
    parser.add_argument("--val_samples", type=int, default=None, help="val only: evaluate a fixed random subset")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--save_predictions", type=str, default=None, help="write per-sample predictions to this json")
    parser.add_argument("--seed", type=int, default=42)
    args = resolve_paths(add_data_args(parser).parse_args())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    summary = load_summary(args)
    if args.split == "test":
        modes = ["test"]
        dataset = TestDataset(args.data_root, build_featurizer(args, summary, boundary="ASR"), args.steps, args.max_neg_num)
    else:
        modes = args.mode.split(",")
        dataset = StitchDataset(args.data_root, build_featurizer(args, summary, "val"), load_mixed_summaries(args.mixed_summary_dir),
                                "val", modes, max_neg_num=args.max_neg_num or 49, steps=args.steps, max_samples=args.val_samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate)

    model = load_checkpoint(VideoClassifier(768, max_steps=args.steps), args.checkpoint).to(device).eval()
    results, predictions = evaluate(model, loader, device, len(modes))

    for mode, res in zip(modes, results):
        if res is not None:
            print("[%s %s] " % (args.split, mode) + "  ".join("%s: %.4f" % (k, v) if isinstance(v, float) else "%s: %s" % (k, v) for k, v in res.items()))
    if args.save_predictions:
        with open(args.save_predictions, "w") as f:
            json.dump({"metrics": dict(zip(modes, results)), "predictions": predictions}, f, indent=1)
        print("saved predictions to", args.save_predictions)


if __name__ == "__main__":
    main()
