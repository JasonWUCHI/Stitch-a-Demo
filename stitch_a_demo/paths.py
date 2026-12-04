import os

from stitch_a_demo.data import ClipFeaturizer, load_json, load_pickle


def add_data_args(parser):
    """Data layout arguments shared by train.py / test.py / inference.py (see README)."""
    parser.add_argument("--data_root", type=str, default="data", help="folder with parsed_summary.json and train/ val/ test/")
    parser.add_argument("--visual_dir", type=str, default=None, help="InternVideo visual features, default: <data_root>/internvideo_feats")
    parser.add_argument("--text_dir", type=str, default=None, help="InternVideo step text features, default: <data_root>/internvideo_textfeats")
    parser.add_argument("--mixed_summary_dir", type=str, default=None, help="mixed summaries, default: <data_root>/mixed_summaries")
    parser.add_argument("--boundary", type=str, default="ASR", choices=["ASR", "DropDTW"], help="clip boundaries for train/val (test always uses ASR)")
    parser.add_argument("--boundary_dir", type=str, default=None, help="DropDTW boundaries, default: <data_root>/dropdtw_boundaries")
    parser.add_argument("--steps", type=int, default=20, help="maximum number of steps per description")
    parser.add_argument("--truncate", type=int, default=50, help="maximum number of 1s feature frames per step clip")
    return parser


def resolve_paths(args):
    args.visual_dir = args.visual_dir or os.path.join(args.data_root, "internvideo_feats")
    args.text_dir = args.text_dir or os.path.join(args.data_root, "internvideo_textfeats")
    args.mixed_summary_dir = args.mixed_summary_dir or os.path.join(args.data_root, "mixed_summaries")
    args.boundary_dir = args.boundary_dir or os.path.join(args.data_root, "dropdtw_boundaries")
    return args


def build_featurizer(args, summary, split=None, boundary=None):
    boundary = boundary or args.boundary
    boundary_dict = None
    if boundary == "DropDTW":
        boundary_dict = load_pickle(os.path.join(args.boundary_dir, "dropdtw15_%s_boundary.pkl" % split))
    return ClipFeaturizer(summary, args.visual_dir, args.text_dir, boundary, boundary_dict, args.truncate)


def load_summary(args):
    return load_json(os.path.join(args.data_root, "parsed_summary.json"))
