"""Stitch a video demonstration for a multistep description with a trained checkpoint.

Two ways to call it:

  # a description from the curated test set
  python inference.py --checkpoint CKPT --test_key 0            # rank the test candidate demos
  python inference.py --checkpoint CKPT --test_key 0 --search   # beam search over per-step clip pools

  # your own description, see examples/query.json
  python inference.py --checkpoint CKPT --query examples/query.json
"""
import os
import json
import argparse

import torch

from stitch_a_demo.data import load_json, load_pickle, pool_candidates
from stitch_a_demo.model import VideoClassifier, load_checkpoint
from stitch_a_demo.paths import add_data_args, build_featurizer, load_summary, resolve_paths


class Stitcher:
    def __init__(self, model, featurizer, device, steps=20, chunk=256):
        self.model = model
        self.f = featurizer
        self.device = device
        self.steps = steps
        self.chunk = chunk
        self.cache = {}

    def step_text(self, steps):
        text = torch.stack([self.f.text(vid)[idx] for vid, idx in steps])
        return text[: self.steps]

    @torch.no_grad()
    def score(self, text, candidates, jointly=True):
        """Score full candidate demos (lists of (vid, step_idx)) for the description `text` (S, d).

        jointly=True pools all candidates together, exactly like the training / test pipeline;
        jointly=False pools each candidate on its own (scores independent of the other candidates).
        """
        S = min(len(text), self.steps)
        scores = []
        for i in range(0, len(candidates), self.chunk):
            chunk = candidates[i:i + self.chunk]
            clips = [[self.f.clip(v, s, self.cache) for v, s in c[:S]] for c in chunk]
            if jointly:
                visual = pool_candidates(clips, self.steps, text.shape[-1])
            else:
                visual = torch.cat([pool_candidates([c], self.steps, text.shape[-1]) for c in clips])
            n = visual.shape[0]
            t = torch.zeros(self.steps, text.shape[-1])
            t[:S] = text[:S]
            mask = torch.zeros(self.steps)
            mask[:S] = 1
            p = self.model(visual.unsqueeze(0).to(self.device),
                           t.view(1, 1, self.steps, -1).expand(1, n, -1, -1).to(self.device),
                           mask.view(1, 1, -1).expand(1, n, -1).to(self.device))
            scores.append(p[0].cpu())
        return torch.cat(scores)

    def beam_search(self, text, step_candidates, beam=5, allow_repeat=False):
        """Pick one clip per step, keeping the `beam` best partial demos after every step."""
        beams = [([], 0.0)]
        for t, pool in enumerate(step_candidates[: self.steps]):
            expanded = [seq + [tuple(c)] for seq, _ in beams for c in pool if allow_repeat or tuple(c) not in seq]
            scores = self.score(text[: t + 1], expanded, jointly=False)
            top = torch.topk(scores, min(beam, len(expanded))).indices.tolist()
            beams = [(expanded[i], float(scores[i])) for i in top]
        return beams


def describe(demo, summary, truncate):
    out = []
    for vid, idx in demo:
        step = summary[vid]["steps"][idx]
        end = min(step["end"], step["start"] + truncate)
        out.append({"vid": vid, "step_idx": idx, "start": step["start"], "end": end, "text": step["text"],
                    "url": "https://www.youtube.com/watch?v=%s&t=%ds" % (vid, step["start"])})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_key", type=str, default=None, help="key of a description in test/parsed_final_dataset.json")
    parser.add_argument("--query", type=str, default=None, help="json file with a custom description, see examples/query.json")
    parser.add_argument("--search", action="store_true", help="test_key: beam search over per-step clip pools instead of ranking fixed candidates")
    parser.add_argument("--pool_size", type=int, default=10, help="test_key --search: similar clips per step (from test_neg_steps.pkl)")
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--allow_repeat", action="store_true", help="--search: allow the same clip for several steps")
    parser.add_argument("--topk", type=int, default=3, help="number of demos to print")
    parser.add_argument("--output", type=str, default=None, help="write the result to this json")
    args = resolve_paths(add_data_args(parser).parse_args())
    assert (args.test_key is None) != (args.query is None), "give exactly one of --test_key / --query"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = load_summary(args)
    model = load_checkpoint(VideoClassifier(768, max_steps=args.steps), args.checkpoint).to(device).eval()
    stitcher = Stitcher(model, build_featurizer(args, summary, boundary="ASR"), device, args.steps)

    gt, candidates, step_candidates = None, None, None
    if args.test_key is not None:
        sample = load_json(os.path.join(args.data_root, "test", "parsed_final_dataset.json"))[args.test_key]
        steps = [(s["Vid"], s["org_step_idx"]) for s in sample]
        gt = steps
        if args.search:
            neg_steps = load_pickle(os.path.join(args.data_root, "test", "test_neg_steps.pkl"))
            step_candidates = [[s] + [(v, i) for v, i, _ in neg_steps.get(s, [])[: args.pool_size]] for s in steps]
        else:
            negatives = load_pickle(os.path.join(args.data_root, "test", "test_ed_hard_combinations.pkl"))[args.test_key]
            candidates = [[tuple(s) for s in c] for c in negatives] + [steps]
    else:
        query = load_json(args.query)
        steps = [tuple(s) for s in query["steps"]]
        if "candidates" in query:
            candidates = [[tuple(s) for s in c] for c in query["candidates"]]
        else:
            step_candidates = [[tuple(s) for s in pool] for pool in query["step_candidates"]]

    text = stitcher.step_text(steps)
    if candidates is not None:
        scores = stitcher.score(text, candidates)
        order = scores.argsort(descending=True).tolist()
        ranked = [(candidates[i], float(scores[i])) for i in order]
    else:
        ranked = stitcher.beam_search(text, step_candidates, args.beam, args.allow_repeat)

    print("Description:")
    for i, (vid, idx) in enumerate(steps[: args.steps]):
        print("  %d. %s" % (i + 1, summary[vid]["steps"][idx]["text"]))
    results = []
    for r, (demo, score) in enumerate(ranked[: args.topk]):
        tag = " (correct demo)" if gt is not None and list(demo) == list(gt[: len(demo)]) else ""
        print("\nDemo #%d  score %.4g%s" % (r + 1, score, tag))
        clips = describe(demo, summary, args.truncate)
        for i, c in enumerate(clips):
            print("  %d. %s [%ds-%ds] %s" % (i + 1, c["vid"], c["start"], c["end"], c["url"]))
        results.append({"score": score, "clips": clips})
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
