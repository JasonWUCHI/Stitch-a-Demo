# [CVPR 2026] Stitch-a-Demo: Video Demonstrations from Multistep Descriptions

[Project Page](https://vision.cs.utexas.edu/projects/stitch-a-demo/) | [Paper](https://arxiv.org/abs/2503.13821)

Stitch-a-Demo assembles a coherent video demonstration from a multistep text description. Given a procedural task, such as a recipe, the method retrieves clips from instructional videos and stitches them so that the final demonstration both matches each step and stays visually coherent across steps.

The model scores a candidate demonstration (one clip per step) against the description: every step becomes a token made of the step's InternVideo text feature and the pooled InternVideo feature of its clip, and a transformer over the step tokens predicts whether the candidate is the correct demonstration. Training uses large-scale weak supervision from HowTo100M. We provide the internvideo text and visual features, as well as step summaries of each video, in HowTo100M.

This repository contains the code to train the model, evaluate it on the Stitch-a-Demo validation and test sets, and run inference with a trained model.

## Installation

```bash
conda create -n stitch-a-demo python=3.12 -y
conda activate stitch-a-demo
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.7 and PyTorch Lightning 2.6. Training and evaluation run on precomputed features, so no video decoding is needed.

## Data

All data is hosted on UT Box. Download each item and arrange it as below (`data/` is the default `--data_root`; every path can also be set individually, see `python train.py -h`).

```
data/
├── parsed_summary.json            # step-by-step summary of every HowTo100M video (steps with start/end seconds and text)
├── internvideo_feats/<vid>.pth.tar       # InternVideo visual features, (num_seconds, 768), one feature per second
├── internvideo_textfeats/<vid>.pth.tar   # InternVideo text features of the summary steps, (num_steps, 768)
├── mixed_summaries/               # training descriptions mixed from 2/3/4 videos (train + val)
│   ├── mixed_summary_parsed_pairs.json
│   ├── mixed_summary_parsed_triplets.json
│   └── mixed_summary_parsed_quartets.json
├── train/
│   ├── train_keys.json            # [{mixed summary name: [source vids]}, ...]
│   ├── train_same_task_vids.json  # vid -> other vids of the same HowTo100M task (`correct` negatives)
│   └── train_neg_steps.pkl        # (vid, step) -> similar steps of other videos (`consistent` negatives)
├── val/
│   ├── val_keys.json
│   ├── val_same_task_vids.json
│   └── val_neg_steps.pkl
├── test/
│   ├── parsed_final_dataset.json        # 100 curated test descriptions with their correct demonstration
│   ├── test_ed_hard_combinations.pkl    # hard negative demonstrations of every test description
│   └── test_neg_steps.pkl               # (vid, step) -> similar steps (clip pools for inference)
└── dropdtw_boundaries/            # optional, only for --boundary DropDTW
    ├── dropdtw15_train_boundary.pkl
    └── dropdtw15_val_boundary.pkl
```

| Item | Size | Download |
| --- | --- | --- |
| `parsed_summary.json` | 390 MB | [Box](https://utexas.box.com/s/9eg8wq5emmp07xlxvkv3482vd55aniyg) |
| `internvideo_feats/` | — | [InternVideo features](https://utexas.box.com/s/k9shnfdoyozfcf9lxbaejshozqynz16h) |
| `internvideo_textfeats/` | — | [Step text features](https://utexas.box.com/s/zl2517b68ro9hwjpt7bo09hyxbdapm90) |
| `mixed_summaries/` | 1.7 GB | [Box](https://utexas.box.com/s/qrxymyh2mzioi0dr3u0ql8wlgrlr1y7r) |
| `train/` | 600 MB | [Box](https://utexas.box.com/s/dsf6jk9klvnncksee5kw8tgr14p1vca4) |
| `val/` | 25 MB | [Box](https://utexas.box.com/s/y5k1mzv0vt646lo8do4euplobv463era) |
| `test/` | 1 MB | [Box](https://utexas.box.com/s/nx4gfc6mvpg5ppb1p7mhw6nx3a3mjk07) |
| `dropdtw_boundaries/` (optional) | 35 MB | [Box](https://utexas.box.com/s/ixq8zg988qtn2jusb28b6oxyochst1rg) |

Only the files listed in the tree above are used. The `train/`, `val/` and `test/` folders on Box also contain extra files from our experiments (e.g. `*_combinations.pkl`, `*_random_keys.json`, `test/cooking_videos/`) that are not needed here, so you can skip them to save space (`test/cooking_videos/` holds the raw test videos if you want to watch the demonstrations).

Check the folder before training or testing:

```bash
python tools/check_data.py --data_root data                 # all splits
python tools/check_data.py --data_root data --splits test   # test only (no mixed summaries needed)
```

### Clip boundaries

A step clip is `internvideo_feats[vid][start:min(end, start + 50)]`. By default (`--boundary ASR`) `start`/`end` are the step timestamps from `parsed_summary.json`, which come from the ASR transcript. For train/val you can instead use DropDTW step localizations (`--boundary DropDTW`, needs `dropdtw_boundaries/`). The test set always uses the ASR boundaries, which are the clip timestamps stored in `test/parsed_final_dataset.json`.

## Training

Our model is trained with 2 `correct` + 2 `consistent` negatives per description, and the checkpoint is selected by the mean rank of the correct demonstration on validation `correct` negatives (best at epoch 7 in our run):

```bash
python train.py --name stitch_a_demo \
    --train_mode correct,consistent --train_mode_num 2,2 --train_max_neg_num 4 \
    --val_mode correct,consistent --max_neg_num 19 \
    --boundary DropDTW --batch_size 32 --val_batch_size 16 --epochs 10 --devices 8
```

`--batch_size` is per GPU. The best checkpoint is written to `checkpoints/<name>/weights-epoch=XX.ckpt` (its path is printed at the end of training) and TensorBoard logs to `tb_logs/<name>/`. Use `--boundary ASR` to train without the DropDTW boundaries, `--val_samples` to validate on a subset of the validation set, and `--resume` to initialize from a checkpoint. Negative modes are `correct`, `consistent` and `hard` (every step replaced by a step of another video).

## Evaluation

With `CKPT` set to the checkpoint from training:

```bash
# curated test set: rank the correct demonstration among its hard negatives
python test.py --checkpoint $CKPT --split test --save_predictions test_predictions.json

# validation set with generated negatives (49 per description and mode)
python test.py --checkpoint $CKPT --split val --mode correct,consistent,hard --boundary DropDTW
```

`test.py` reports, for every negative mode:
- `R@1/5/10`: how often the correct demonstration is ranked within the top 1/5/10 candidates (ties count against it)
- `mean_rank` / `median_rank`: rank of the correct demonstration
- `step_acc`: fraction of steps where the top-ranked demonstration uses the correct clip

The full validation set has 105k descriptions; use `--val_samples N` to evaluate a fixed random subset.

## Inference

`inference.py` stitches a demonstration for a description in one of two ways: it ranks a set of full candidate demonstrations, or it builds one step by step with a beam search over a clip pool for every step.

```bash
# a test description: rank its candidate demonstrations
python inference.py --checkpoint $CKPT --test_key 0

# a test description: beam search over the correct clip + 10 similar clips per step
python inference.py --checkpoint $CKPT --test_key 0 --search --pool_size 10 --beam 5

# your own description and clip pools
python inference.py --checkpoint $CKPT --query examples/query.json --output demo.json
```

The output lists the clips of the best demonstrations with their YouTube links and timestamps. In a query file (`examples/query.json`), `steps` lists the `(vid, step_idx)` summary steps whose text features form the description, and either `candidates` (full demonstrations, one `(vid, step_idx)` clip per step) or `step_candidates` (a clip pool for every step) gives the clips to choose from.

## Code structure

```
stitch_a_demo/model.py    # VideoClassifier (the Stitch-a-Demo scoring model) and checkpoint loading
stitch_a_demo/data.py     # clip featurization, train/val negative generation, test set
stitch_a_demo/metrics.py  # ranking metrics
train.py / test.py / inference.py
tools/check_data.py       # checks a downloaded data folder
```

## InternVideo features for HowTo100M

We also provide the step-by-step text summaries and InternVideo features (both visual and text) for 300k+ HowTo100M videos, which can be used independently of this code.

| Resource | Description | Download |
| --- | --- | --- |
| InternVideo features | Video features for candidate instructional clips. | [Download from Box](https://utexas.box.com/s/k9shnfdoyozfcf9lxbaejshozqynz16h) |
| Step text features | Text features for each procedure step. | [Download from Box](https://utexas.box.com/s/zl2517b68ro9hwjpt7bo09hyxbdapm90) |
| Video summaries and localizations | Text summaries and temporal localizations for each video. | [Download from Box](https://utexas.box.com/s/9eg8wq5emmp07xlxvkv3482vd55aniyg) |


## Acknowledgements

We thank the [InternVideo](https://github.com/OpenGVLab/InternVideo) team for releasing the pretrained model we used to extract visual features from video clips and text features from step descriptions. We also thank the [HowTo100M](https://www.di.ens.fr/willow/research/howto100m/) team for making available the instructional video dataset we used to train Stitch-a-Demo.

## Citation

To use the extracted features or code, please cite the following:

```bibtex
@InProceedings{Wu_2026_CVPR,
    author    = {Wu, Chi Hsuan and Ashutosh, Kumar and Grauman, Kristen},
    title     = {Stitch-a-Demo: Creating Video Demonstrations from Multistep Descriptions},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {23988-23999}
}
```
