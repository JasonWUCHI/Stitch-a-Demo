# [CVPR 2026] Stitch-a-Demo: Video Demonstrations from Multistep Descriptions

[Project Page](https://vision.cs.utexas.edu/projects/stitch-a-demo/) | [Paper](https://arxiv.org/abs/2503.13821)

## Release Timeline
1. June 11th, we release the summary of the HowTo100M Videos and their summarized text and video internvideo features.
2. TODO: Release stitch-a-demo training/testing dataset
3. TODO: Code release.

## Overview

Stitch-a-Demo assembles a coherent video demonstration from a multistep text description. Given a procedural task, such as a recipe or instruction manual, the method retrieves and stitches clips from instructional videos so that the final demonstration both matches each step and remains visually coherent across steps.

The method is retrieval-based: it searches over candidate video clips, scores step-level correctness and cross-step coherence, and selects a sequence of clips that best demonstrates the full procedure. The training pipeline uses large-scale weak supervision and hard negatives to improve both correctness and coherence.

## Internvideo features for HowTo100M

We provide the text step-by-step summaries and internvideo features (both visual and text) for 300k+ HowTo100M videos. Download each file/folder from Box shown below.

| Resource | Description | Download |
| --- | --- | --- |
| InternVideo features | Video features for candidate instructional clips. | [Download from Box](https://utexas.box.com/s/k9shnfdoyozfcf9lxbaejshozqynz16h) |
| Step text features | Text features for each procedure step. | [Download from Box](https://utexas.box.com/s/zl2517b68ro9hwjpt7bo09hyxbdapm90) |
| Video summaries and localizations | Text summaries and temporal localizations for each video. | [Download from Box](https://utexas.box.com/s/9eg8wq5emmp07xlxvkv3482vd55aniyg) |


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