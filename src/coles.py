"""CoLES-style sequence encoder: data access, model, contrastive loss, embedding.

The encoder embeds each categorical field, appends the transformed numeric
fields, and runs a single-layer GRU; the last hidden state is the history's
embedding. Pretraining follows CoLES (Babaev et al., 2022, not read in full):
several random contiguous slices of the same history are positives, slices of
other histories in the batch are negatives. The loss here is a supervised
contrastive (multi-positive InfoNCE) loss on L2-normalised slice embeddings.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

FIELDS = ("app_id", "product", "flag", "lengths", "cats", "nums")


class Sequences:
    """All histories from data/sequences, concatenated in shard order."""

    def __init__(self, files):
        parts = {k: [] for k in FIELDS}
        ready = set()
        for f in files:
            with np.load(f) as z:
                for k in FIELDS:
                    parts[k].append(z[k])
                ready.add(bool(z["nums_ready"]) if "nums_ready" in z else False)
        if len(ready) != 1:
            raise ValueError("sequence files mix raw and preprocessed numeric fields")
        # replication builds store numeric fields already scaled (src/10_build_replication.py)
        self.nums_ready = ready.pop()
        for k in FIELDS:
            setattr(self, k, np.concatenate(parts[k]))
        self.lengths = self.lengths.astype(np.int64)
        self.offsets = np.r_[0, np.cumsum(self.lengths)]
        self.vocab = self.cats.max(axis=0).astype(int) + 1   # 0 is padding

    def __len__(self):
        return len(self.lengths)

    def shuffle_within(self, seed):
        """Shuffled-sequence control: permute transaction order inside every
        history once. Field values, including days_before, are kept, so only
        the order is destroyed."""
        rng = np.random.default_rng(seed)
        hist = np.repeat(np.arange(len(self), dtype=np.int32), self.lengths)
        order = np.lexsort((rng.random(len(hist)), hist))
        self.cats, self.nums = self.cats[order], self.nums[order]

    def batch(self, starts, lens, device):
        """Padded tensors for the segments [starts, starts + lens)."""
        lens = np.asarray(lens, dtype=np.int64)
        width = int(lens.max())
        idx = np.asarray(starts)[:, None] + np.arange(width)[None, :]
        valid = np.arange(width)[None, :] < lens[:, None]
        idx = np.where(valid, idx, 0)
        cats = np.where(valid[..., None], self.cats[idx], 0).astype(np.int64)
        x = self.nums[idx] if self.nums_ready else transform_nums(self.nums[idx])
        nums = np.where(valid[..., None], x, 0).astype(np.float32)
        return (torch.from_numpy(cats).to(device), torch.from_numpy(nums).to(device),
                torch.from_numpy(lens))


def transform_nums(nums):
    """amnt as is; days_before and hour_diff on a signed log scale."""
    x = nums.astype(np.float32)
    x[..., 1:] = np.sign(x[..., 1:]) * np.log1p(np.abs(x[..., 1:]))
    return x


class Encoder(nn.Module):
    def __init__(self, vocab, n_num=3, emb_dim=16, hidden=256):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(int(v), min(emb_dim, int(v)), padding_idx=0)
                                  for v in vocab)
        d_in = sum(e.embedding_dim for e in self.embs) + n_num
        self.norm = nn.LayerNorm(d_in)
        self.gru = nn.GRU(d_in, hidden, batch_first=True)
        self.hidden = hidden

    def forward(self, cats, nums, lengths):
        x = torch.cat([e(cats[..., j]) for j, e in enumerate(self.embs)] + [nums], dim=-1)
        x = self.norm(x)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1]


def sample_slices(seq, hist_ids, k, min_len, max_len, rng):
    """k random contiguous slices per history; returns starts, lengths, labels."""
    n = seq.lengths[hist_ids].repeat(k)
    lo = np.minimum(min_len, n)
    hi = np.minimum(max_len, n)
    lens = rng.integers(lo, hi + 1)
    starts = seq.offsets[hist_ids].repeat(k) + rng.integers(0, n - lens + 1)
    labels = np.arange(len(hist_ids)).repeat(k)
    return starts, lens, labels


def contrastive_loss(z, labels, temperature):
    z = F.normalize(z.float(), dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    pos = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(log_prob.masked_fill(~pos, 0).sum(1) / pos.sum(1)).mean()


@torch.no_grad()
def embed_all(model, seq, device, batch_size=1024, amp=False):
    """Embedding of every history (all kept transactions), in original order."""
    model.eval()
    out = np.empty((len(seq), model.hidden), dtype=np.float32)
    order = np.argsort(seq.lengths, kind="stable")
    for i in range(0, len(order), batch_size):
        ids = order[i: i + batch_size]
        cats, nums, lens = seq.batch(seq.offsets[ids], seq.lengths[ids], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out[ids] = model(cats, nums, lens).float().cpu().numpy()
    return out
