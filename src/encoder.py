"""Small GRU event encoder, pretrained with next-event prediction on
unlabeled account histories (no loan labels are used)."""
import numpy as np
import torch
import torch.nn as nn

WIN = 128


class EventGRU(nn.Module):
    def __init__(self, n_kind, n_amt, n_gap, n_bal, d=32, h=64):
        super().__init__()
        self.ek = nn.Embedding(n_kind + 1, d)  # 0 = pad
        self.ea = nn.Embedding(n_amt + 1, d)
        self.eg = nn.Embedding(n_gap + 1, d)
        self.eb = nn.Embedding(n_bal + 1, d)
        self.gru = nn.GRU(d, h, batch_first=True)
        self.head_k = nn.Linear(h, n_kind + 1)
        self.head_a = nn.Linear(h, n_amt + 1)

    def forward(self, k, a, g, b):
        x = self.ek(k) + self.ea(a) + self.eg(g) + self.eb(b)
        out, _ = self.gru(x)
        return out


def build_arrays(t, kind_vocab):
    """Per account arrays of token ids (1-based, 0 is padding)."""
    k = t["kind"].map(kind_vocab).fillna(0).astype(int).values
    a = t["amt_b"].values + 1
    g = t["gap_b"].values + 1
    b = t["bal_b"].values + 1
    ids = t["account_id"].values
    seqs = {}
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    for s, e in zip(starts[:-1], starts[1:]):
        seqs[ids[s]] = np.stack([k[s:e], a[s:e], g[s:e], b[s:e]])
    return seqs


def windows(seqs):
    out = []
    for arr in seqs.values():
        n = arr.shape[1]
        for s in range(0, max(n - 1, 1), WIN):
            w = arr[:, s:s + WIN + 1]
            if w.shape[1] >= 8:
                out.append(w)
    return out


def pad(batch, L):
    X = np.zeros((len(batch), 4, L), dtype=np.int64)
    for i, w in enumerate(batch):
        X[i, :, :w.shape[1]] = w
    return torch.from_numpy(X)


def pretrain(seqs, sizes, epochs=4, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EventGRU(*sizes)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    W = windows(seqs)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    history = []
    for ep in range(epochs):
        order = rng.permutation(len(W))
        tot, nb = 0.0, 0
        for i in range(0, len(order), 64):
            X = pad([W[j] for j in order[i:i + 64]], WIN + 1)
            inp, tgt = X[:, :, :-1], X[:, :, 1:]
            h = model(inp[:, 0], inp[:, 1], inp[:, 2], inp[:, 3])
            loss = ce(model.head_k(h).reshape(-1, model.head_k.out_features), tgt[:, 0].reshape(-1)) \
                + ce(model.head_a(h).reshape(-1, model.head_a.out_features), tgt[:, 1].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        history.append(tot / nb)
        log(f"epoch {ep + 1} loss {tot / nb:.4f} windows {len(W)}")
    return model, history


@torch.no_grad()
def embed(model, seqs, account_ids, last=256):
    """Embedding = final hidden state and mean hidden state over the last
    `last` events before the cutoff."""
    model.eval()
    rows = []
    for aid in account_ids:
        arr = seqs[aid][:, -last:]
        X = torch.from_numpy(arr[None].astype(np.int64))
        h = model(X[:, 0], X[:, 1], X[:, 2], X[:, 3])[0]
        rows.append(torch.cat([h[-1], h.mean(0)]).numpy())
    return np.vstack(rows)
