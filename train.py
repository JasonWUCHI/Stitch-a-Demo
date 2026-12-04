import os
import random
import argparse

import numpy as np
import torch
import torchmetrics
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from stitch_a_demo.data import StitchDataset, collate, load_mixed_summaries
from stitch_a_demo.metrics import ranks_of_label, score_batch
from stitch_a_demo.model import VideoClassifier, load_checkpoint
from stitch_a_demo.paths import add_data_args, build_featurizer, load_summary, resolve_paths


class TrainModule(pl.LightningModule):
    def __init__(self, model, args):
        super().__init__()
        self.model = model
        self.args = args
        self.val_modes = args.val_mode.split(",")
        self.bce = torch.nn.BCELoss()
        self.train_loss = torchmetrics.MeanMetric()
        self.val_rank = torch.nn.ModuleList([torchmetrics.MeanMetric() for _ in self.val_modes])
        self.val_r1 = torch.nn.ModuleList([torchmetrics.MeanMetric() for _ in self.val_modes])

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.wd)

    def training_step(self, batch, batch_idx):
        p, _ = score_batch(self.model, batch, self.device)
        target = torch.nn.functional.one_hot(batch["label"], num_classes=p.shape[1]).float()
        loss = self.bce(p, target)
        self.train_loss.update(loss.detach())
        self.log("train/bce_loss", loss, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        print("Train BCE loss: {:.4f}".format(self.train_loss.compute()))
        self.train_loss.reset()

    def validation_step(self, batch, batch_idx):
        _, scores = score_batch(self.model, batch, self.device)
        ranks = torch.tensor(ranks_of_label(scores, batch["label"].to(self.device)), device=self.device, dtype=torch.float)
        for m in range(len(self.val_modes)):
            sel = batch["mode"].to(self.device) == m
            if sel.any():
                self.val_rank[m].update(ranks[sel])
                self.val_r1[m].update((ranks[sel] == 1).float())

    def on_validation_epoch_end(self):
        for m, mode in enumerate(self.val_modes):
            if self.val_rank[m].update_called:
                rank, r1 = self.val_rank[m].compute(), self.val_r1[m].compute()
                self.log("val/%s_mean_rank" % mode, rank, prog_bar=True)
                self.log("val/%s_R@1" % mode, r1, prog_bar=True)
                print("[val %s] mean rank %.3f  R@1 %.4f" % (mode, rank, r1))
            self.val_rank[m].reset()
            self.val_r1[m].reset()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True, help="experiment name (checkpoints go to <output_dir>/<name>)")
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--train_mode", type=str, default="correct,consistent", help="negative modes used in training")
    parser.add_argument("--train_mode_num", type=str, default="2,2", help="negatives per train mode, must sum to --train_max_neg_num")
    parser.add_argument("--train_max_neg_num", type=int, default=4)
    parser.add_argument("--val_mode", type=str, default="correct,consistent", help="negative modes evaluated during validation")
    parser.add_argument("--max_neg_num", type=int, default=19, help="negatives per validation sample")
    parser.add_argument("--val_samples", type=int, default=None, help="validate on a fixed random subset of val descriptions")
    parser.add_argument("--resume", type=str, default=None, help="initialize from a checkpoint")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--limit_train_batches", type=float, default=1.0)
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    args = resolve_paths(add_data_args(parser).parse_args())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    summary = load_summary(args)
    mixed_summary = load_mixed_summaries(args.mixed_summary_dir)
    train_set = StitchDataset(args.data_root, build_featurizer(args, summary, "train"), mixed_summary, "train",
                              args.train_mode.split(","), [int(n) for n in args.train_mode_num.split(",")],
                              args.train_max_neg_num, args.steps)
    val_set = StitchDataset(args.data_root, build_featurizer(args, summary, "val"), mixed_summary, "val",
                            args.val_mode.split(","), max_neg_num=args.max_neg_num, steps=args.steps,
                            max_samples=args.val_samples)
    print("train samples: %d, val samples: %d" % (len(train_set), len(val_set)))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=args.val_batch_size, num_workers=args.num_workers, collate_fn=collate)

    model = VideoClassifier(768, max_steps=args.steps)
    if args.resume:
        load_checkpoint(model, args.resume)

    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=os.path.join(args.output_dir, args.name),
        filename="weights-{epoch:02d}",
        monitor="val/%s_mean_rank" % args.val_mode.split(",")[0],
        mode="min",
        save_top_k=1,
    )
    trainer = pl.Trainer(
        devices=args.devices,
        max_epochs=args.epochs,
        callbacks=[checkpoint],
        logger=pl.loggers.TensorBoardLogger("tb_logs", args.name),
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )
    trainer.fit(TrainModule(model, args), train_loader, val_loader)
    print("best checkpoint:", checkpoint.best_model_path)


if __name__ == "__main__":
    main()
