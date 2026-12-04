import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding over the step axis."""

    def __init__(self, d_model, max_len):
        super().__init__()
        encoding = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        _2i = torch.arange(0, d_model, step=2).float()
        encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))
        # buffer, not a parameter: it is not part of the saved state_dict
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        return self.encoding[:seq_len].unsqueeze(0).expand(batch_size, -1, -1)


def pool_frames(frame_feats, frame_mask):
    """Average the valid frames of every step clip.

    frame_feats: (..., T, d) frame-level InternVideo features of each step clip
    frame_mask:  (..., T)    1 for real frames, 0 for padding
    returns:     (..., d)    zero vector for steps without frames
    """
    mask = frame_mask.unsqueeze(-1)
    mask_sum = mask.sum(dim=-2).clamp(min=1.0)
    return (frame_feats * mask).sum(dim=-2) / mask_sum


class VideoClassifier(nn.Module):
    """Scores how well a sequence of step clips demonstrates a multistep description.

    Every step contributes one token: [pooled clip feature ; step text feature] -> fc1.
    A transformer encoder runs over the step tokens of each candidate and a linear head
    turns the averaged output into a probability that the candidate is the correct demo.
    """

    def __init__(self, d=768, nhead=8, num_layers=4, max_steps=20):
        super().__init__()
        self.nhead = nhead
        self.fc1 = nn.Linear(d * 2, d)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.prediction_head = nn.Linear(d, 1)
        self.positional_encoding = PositionalEncoding(d, max_steps)

    def forward(self, visual, text, step_mask):
        """
        visual:    (B, N, S, d) pooled clip feature of each step for N candidates
        text:      (B, N, S, d) step text features (identical across the N candidates)
        step_mask: (B, N, S)    1 for real steps, 0 for padding
        returns:   (B, N)       probability of each candidate being the correct demo
        """
        n = visual.shape[1]
        x = self.fc1(torch.cat((visual, text), dim=-1))
        x = x.view(-1, x.shape[-2], x.shape[-1])
        x = x + self.positional_encoding(x)

        # NOTE: kept exactly as in the original training code so the paper results
        # reproduce. This is a *float* attention mask, which PyTorch adds to the attention
        # logits (+1 between real steps, +0 otherwise); it is not a hard padding mask.
        step_mask = step_mask.reshape(-1, step_mask.shape[-1]).float()
        step_mask = step_mask.unsqueeze(1).expand(-1, self.nhead, -1)
        attn_mask = step_mask.unsqueeze(3) * step_mask.unsqueeze(2)
        attn_mask = attn_mask.reshape(-1, attn_mask.shape[-2], attn_mask.shape[-1])

        out = self.transformer_encoder(x.transpose(1, 0), attn_mask).transpose(1, 0)
        out = out.mean(dim=1)

        p = torch.sigmoid(self.prediction_head(out)).squeeze(1)
        return p.view(-1, n)


def load_checkpoint(model, path, map_location="cpu"):
    """Load either a Lightning .ckpt (keys prefixed with `model.`) or a plain state_dict."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model
