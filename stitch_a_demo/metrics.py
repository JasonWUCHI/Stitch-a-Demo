import statistics

import torch


def score_batch(model, batch, device):
    """Run the model on a collated batch; padded candidates get score -inf."""
    visual = batch["visual"].to(device)
    n = visual.shape[1]
    text = batch["text"].to(device).unsqueeze(1).expand(-1, n, -1, -1)
    step_mask = batch["step_mask"].to(device).unsqueeze(1).expand(-1, n, -1)
    p = model(visual, text, step_mask)
    return p, p.masked_fill(~batch["cand_mask"].to(device), float("-inf"))


def ranks_of_label(scores, labels):
    """1-based rank of the correct candidate; ties count against it."""
    gt = scores.gather(1, labels.view(-1, 1))
    others = scores >= gt
    others[torch.arange(len(labels)), labels] = False
    return (others.sum(dim=1) + 1).tolist()


def step_hits(scores, labels, histories):
    """Per-step hits of the top-1 demo: does its clip match the correct clip of that step?"""
    hits = []
    top = scores.argmax(dim=1).tolist()
    for b, (t, l) in enumerate(zip(top, labels.tolist())):
        for pred, gt in zip(histories[b][t], histories[b][l]):
            if gt[0] == "end":
                break
            hits.append(float(list(pred) == list(gt)))
    return hits


def summarize(ranks, hits=None):
    n = len(ranks)
    out = {
        "num_samples": n,
        "R@1": sum(r == 1 for r in ranks) / n,
        "R@5": sum(r <= 5 for r in ranks) / n,
        "R@10": sum(r <= 10 for r in ranks) / n,
        "mean_rank": sum(ranks) / n,
        "median_rank": statistics.median(ranks),
    }
    if hits:
        out["step_acc"] = sum(hits) / len(hits)
    return out
