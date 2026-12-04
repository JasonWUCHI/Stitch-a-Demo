import os
import json
import math
import heapq
import pickle
import random
import itertools
from itertools import islice

import torch
from torch.utils.data import Dataset

MIXED_SUMMARY_FILES = ["mixed_summary_parsed_pairs.json", "mixed_summary_parsed_triplets.json", "mixed_summary_parsed_quartets.json"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_mixed_summaries(mixed_summary_dir):
    """Merge the pair/triplet/quartet mixed summaries into one dict: filename -> list of steps."""
    mixed_summary = {}
    for name in MIXED_SUMMARY_FILES:
        mixed_summary.update(load_json(os.path.join(mixed_summary_dir, name)))
    return mixed_summary


def flatten_keys(keys_list):
    """`*_keys.json` is a list of {mixed summary filename: [source vids]}."""
    keys, vids = [], []
    for item in keys_list:
        for key, key_vids in item.items():
            keys.append(key)
            vids.append(key_vids)
    return keys, vids


class ClipFeaturizer:
    """Turns (vid, step index) clips into pooled InternVideo step features.

    Clip boundaries come from the ASR-aligned step timestamps in `parsed_summary.json`
    (boundary="ASR") or from DropDTW boundaries (boundary="DropDTW", train/val only).
    Features are indexed per second, so a clip is `feats[start:min(end, start + truncate)]`.
    """

    def __init__(self, summary, visual_dir, text_dir, boundary="ASR", boundary_dict=None, truncate=50):
        self.summary = summary
        self.visual_dir = visual_dir
        self.text_dir = text_dir
        self.boundary = boundary
        self.boundary_dict = boundary_dict
        self.truncate = truncate
        if boundary == "DropDTW":
            assert boundary_dict is not None, "DropDTW boundaries require --boundary_dir"

    def visual(self, vid):
        return torch.load(os.path.join(self.visual_dir, "%s.pth.tar" % vid), map_location="cpu")

    def text(self, vid):
        return torch.load(os.path.join(self.text_dir, "%s.pth.tar" % vid), map_location="cpu")

    def bounds(self, vid, step_idx):
        if self.boundary == "ASR":
            step = self.summary[vid]["steps"][step_idx]
            return step["start"], step["end"]

        bound = self.boundary_dict[vid][step_idx]
        # DropDTW may drop a step: fall back to a 10s window after the closest earlier step
        d = 1
        while bound is None:
            bound = self.boundary_dict[vid][step_idx - d]
            d += 1
        start, end = bound
        if d > 1:
            start, end = end, end + 10
        return start, end

    def clip(self, vid, step_idx, cache):
        if vid not in cache:
            cache[vid] = self.visual(vid)
        start, end = self.bounds(vid, step_idx)
        return cache[vid][start:min(end, start + self.truncate)]


def pool_candidates(candidates, steps, d=768):
    """Pool a list of candidate clip sequences into a (N, steps, d) tensor.

    candidates: list of N lists of frame tensors (T_i, d), one per step.
    Matches the original pipeline: every step's frame *sum* is divided by the longest
    clip among all candidates of the sample (the padded-block mask used in training),
    and steps past the end of the sequence stay zero.
    """
    t_max = max([clip.shape[0] for cand in candidates for clip in cand] + [1])
    out = torch.zeros(len(candidates), steps, d)
    for i, cand in enumerate(candidates):
        for s, clip in enumerate(cand[:steps]):
            if clip.shape[0] > 0:
                out[i, s] = clip.float().sum(dim=0)
    return out / t_max


def pad_history(history, steps):
    history = [list(h) for h in history[:steps]]
    return history + [["end", -1]] * (steps - len(history))


class StitchDataset(Dataset):
    """Train/val samples: a mixed multistep description + its correct demo + negative demos.

    Negative modes (see the paper):
      correct:    swap the source videos with other videos of the same task (wrong content)
      consistent: replace up to 3 steps with visually similar steps from other videos (incoherent)
      hard:       compose every step from similar steps of other videos
    The correct demo is always the last candidate (label = max_neg_num).
    """

    def __init__(self, data_root, featurizer, mixed_summary, split, modes=("correct",), mode_num=None, max_neg_num=19, steps=20, max_samples=None, seed=0):
        keys, vids = flatten_keys(load_json(os.path.join(data_root, split, "%s_keys.json" % split)))
        if max_samples is not None and max_samples < len(keys):
            idx = sorted(random.Random(seed).sample(range(len(keys)), max_samples))
            keys, vids = [keys[i] for i in idx], [vids[i] for i in idx]
        self.keys, self.vids = keys, vids
        self.same_task_vids = load_json(os.path.join(data_root, split, "%s_same_task_vids.json" % split))
        self.neg_steps = load_pickle(os.path.join(data_root, split, "%s_neg_steps.pkl" % split))

        self.f = featurizer
        self.summary = featurizer.summary
        self.mixed_summary = mixed_summary
        self.split = split
        self.modes = list(modes)
        self.steps = steps
        self.max_neg_num = max_neg_num
        self.all_vids = [v for vs in vids for v in vs]

        if split == "train":
            # train: every sample mixes the modes, e.g. correct,consistent with 2,2
            mode_num = list(mode_num) if mode_num is not None else [max_neg_num]
            assert len(mode_num) == len(self.modes) and sum(mode_num) == max_neg_num
            self.neg_sample_num = dict(zip(self.modes, mode_num))
        else:
            # val/eval: every sample is evaluated once per mode with max_neg_num negatives
            self.neg_sample_num = {m: max_neg_num for m in self.modes}

    def __len__(self):
        return len(self.keys) * (len(self.modes) if self.split != "train" else 1)

    def _step_clips(self, combination, cache):
        return [self.f.clip(vid, step_idx, cache) for vid, step_idx in combination]

    def _random_step(self):
        vid = random.choice(self.all_vids)
        return (vid, random.randrange(len(self.summary[vid]["steps"])), 1.0)

    def correct_negatives(self, mixed, vids, n):
        vid_candidate = self.same_task_vids.get(vids[0], [])
        if len(vid_candidate) <= 1:
            vid_candidate = vids
        vid_candidate = vid_candidate[:10]

        combos = []
        for combination in itertools.combinations(vid_candidate, len(vids)):
            if list(combination) == list(vids):
                continue  # identical to the correct demo
            mapping = dict(zip(vids, combination))
            history = []
            for step in mixed:
                sub_vid = mapping[step["Vid"]]
                # map the step to the same relative position in the substitute video
                step_idx = step["org_step_idx"] * len(self.summary[sub_vid]["steps"]) // len(self.summary[step["Vid"]]["steps"])
                history.append((sub_vid, step_idx))
            combos.append(history)
            if len(combos) == n:
                break
        return combos

    def consistent_negatives(self, mixed, n):
        vid_seq = [step["Vid"] for step in mixed]
        # prefer steps in the middle of a run from the same video, then the last step of a run
        sub_indices = [i for i in range(1, len(vid_seq) - 1) if vid_seq[i - 1] == vid_seq[i] == vid_seq[i + 1]]
        if len(sub_indices) < 3:
            sub_indices += [i for i in range(1, len(vid_seq) - 1) if vid_seq[i - 1] == vid_seq[i] != vid_seq[i + 1]]
        if len(sub_indices) < 3:
            sub_indices = random.sample(range(len(mixed)), 3) if len(mixed) >= 3 else list(range(len(mixed)))
        sub_indices = list(dict.fromkeys(sub_indices))[:3]

        num_samples = math.ceil(n ** (1 / len(sub_indices)))
        all_negatives = [self.neg_steps.get((mixed[i]["Vid"], mixed[i]["org_step_idx"]), [])[:num_samples] for i in sub_indices]

        base = [(step["Vid"], step["org_step_idx"]) for step in mixed]
        combos = []
        for combination in islice(itertools.product(*all_negatives), n):
            history = list(base)
            for sub_index, (vid, step_idx, _) in zip(sub_indices, combination):
                history[sub_index] = (vid, step_idx)
            combos.append(history)
        return combos

    def hard_negatives(self, mixed, n):
        num_samples = math.ceil(n ** (1 / len(mixed)))
        count = 1  # only expand steps until there are enough combinations
        all_negatives = []
        for step in mixed:
            if self.split == "train":
                k = 1 if count > n else num_samples
                candidate = [self._random_step() for _ in range(k)]
            else:
                candidate = self.neg_steps.get((step["Vid"], step["org_step_idx"]), []) or [self._random_step()]
                candidate = [max(candidate, key=lambda x: x[2])] if count > n else heapq.nlargest(num_samples, candidate, key=lambda x: x[2])
            count *= len(candidate)
            all_negatives.append(candidate)
        return [[(vid, idx) for vid, idx, _ in c] for c in islice(itertools.product(*all_negatives), n)]

    def negatives(self, mode, mixed, vids, n):
        if mode == "correct":
            combos = self.correct_negatives(mixed, vids, n)
        elif mode == "consistent":
            combos = self.consistent_negatives(mixed, n)
        elif mode == "hard":
            combos = self.hard_negatives(mixed, n)
        else:
            raise ValueError("unknown negative mode %s" % mode)
        if len(combos) == 0:
            # e.g. no other same-task videos: fall back to random hard negatives
            combos = [[self._random_step()[:2] for _ in mixed] for _ in range(n)]
        # repeat to the requested number of negatives (as in the original code)
        return (combos * (n // len(combos) + 1))[:n]

    def __getitem__(self, idx):
        n_keys = len(self.keys)
        key, vids = self.keys[idx % n_keys], self.vids[idx % n_keys]
        mode_idx = idx // n_keys
        mixed = self.mixed_summary[key][: self.steps]

        positive = [(step["Vid"], step["org_step_idx"]) for step in mixed]
        if self.split == "train":
            combos = []
            for mode in self.modes:
                combos += self.negatives(mode, mixed, vids, self.neg_sample_num[mode])
        else:
            mode = self.modes[mode_idx]
            combos = self.negatives(mode, mixed, vids, self.neg_sample_num[mode])
        combos.append(positive)

        text_cache = {vid: self.f.text(vid) for vid in vids}
        text = torch.zeros(self.steps, text_cache[vids[0]].shape[-1])
        for s, (vid, step_idx) in enumerate(positive):
            text[s] = text_cache[vid][step_idx]
        step_mask = torch.zeros(self.steps)
        step_mask[: len(positive)] = 1

        cache = {}
        visual = pool_candidates([self._step_clips(c, cache) for c in combos], self.steps, text.shape[-1])
        return {
            "visual": visual,
            "text": text,
            "step_mask": step_mask,
            "label": torch.tensor(len(combos) - 1),
            "mode": mode_idx,
            "key": key,
            "history": [pad_history(c, self.steps) for c in combos],
        }


class TestDataset(Dataset):
    """The curated Stitch-a-Demo test set.

    `test/parsed_final_dataset.json` holds 100 multistep descriptions with their correct demo
    ({Vid, org_step_idx, start, end} per step); `test/test_ed_hard_combinations.pkl` holds the
    hard negative demos of every description. Clips use the ASR step boundaries.
    """

    def __init__(self, data_root, featurizer, steps=20, max_neg_num=None):
        self.samples = load_json(os.path.join(data_root, "test", "parsed_final_dataset.json"))
        self.negatives = load_pickle(os.path.join(data_root, "test", "test_ed_hard_combinations.pkl"))
        self.keys = list(self.samples.keys())
        self.f = featurizer
        self.steps = steps
        self.max_neg_num = max_neg_num

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        positive = [(step["Vid"], step["org_step_idx"]) for step in self.samples[key]][: self.steps]
        combos = [[tuple(s) for s in c][: self.steps] for c in self.negatives[key]][: self.max_neg_num]
        combos.append(positive)

        text_cache = {}
        text = torch.zeros(self.steps, 768)
        for s, (vid, step_idx) in enumerate(positive):
            if vid not in text_cache:
                text_cache[vid] = self.f.text(vid)
            text[s] = text_cache[vid][step_idx]
        step_mask = torch.zeros(self.steps)
        step_mask[: len(positive)] = 1

        cache = {}
        visual = pool_candidates([[self.f.clip(v, i, cache) for v, i in c] for c in combos], self.steps)
        return {
            "visual": visual,
            "text": text,
            "step_mask": step_mask,
            "label": torch.tensor(len(combos) - 1),
            "mode": 0,
            "key": key,
            "history": [pad_history(c, self.steps) for c in combos],
        }


def collate(batch):
    """Pad the candidate axis (test samples have different numbers of negatives)."""
    n_max = max(b["visual"].shape[0] for b in batch)
    B, (S, d) = len(batch), batch[0]["text"].shape
    visual = torch.zeros(B, n_max, S, d)
    cand_mask = torch.zeros(B, n_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["visual"].shape[0]
        visual[i, :n] = b["visual"]
        cand_mask[i, :n] = True
    return {
        "visual": visual,
        "text": torch.stack([b["text"] for b in batch]),
        "step_mask": torch.stack([b["step_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "cand_mask": cand_mask,
        "mode": torch.tensor([b["mode"] for b in batch]),
        "key": [b["key"] for b in batch],
        "history": [b["history"] for b in batch],
    }
