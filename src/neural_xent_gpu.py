# Title: Neural measure (GPU)
# Description: The same model and training as neural_xent.py, with a --device option, as
#   run on Kaggle.
# Inputs: TABLE.tsv, CELLS.txt, OUT.json, options --train, --dev, --test, --seed,
#   --device
# Outputs: OUT.json
# Dependencies: Python 3, pandas, PyTorch
# Author: Ahmad Yasin
# License: MIT

import argparse
import json
import math
import random
import time

import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("cells")
ap.add_argument("out")
ap.add_argument("--train", type=int, default=160)
ap.add_argument("--dev", type=int, default=20)
ap.add_argument("--test", type=int, default=40)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--copy_random", type=int, default=1500)
ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
a = ap.parse_args()
torch.set_num_threads(a.threads)
random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)
DEV = torch.device(a.device)
cells = [c.strip() for c in open(a.cells) if c.strip()]
df = pd.read_csv(a.table, sep="\t", dtype=str, keep_default_na=False)
df = df[df.cell.isin(cells)]
df["form"] = df.form.str.lower()
df["lexeme"] = df.lexeme.str.lower()
lex = sorted(df.lexeme.unique())
random.shuffle(lex)
need = a.train + a.dev + a.test
if len(lex) < need:
    raise SystemExit(f"only {len(lex)} lexemes, need {need}")
tr, dv, te = (
    set(lex[: a.train]),
    set(lex[a.train : a.train + a.dev]),
    set(lex[a.train + a.dev : need]),
)
PAD, BOS, EOS = (0, 1, 2)
chars = sorted({c for w in pd.concat([df.form, df.lexeme]) for c in w})
feats = sorted({f for c in cells for f in c.split(";")})
vocab = ["<pad>", "<s>", "</s>"] + [f"F:{f}" for f in feats] + chars
ix = {t: i for i, t in enumerate(vocab)}


def enc(row):
    src = [ix[f"F:{f}"] for f in row.cell.split(";")] + [ix[c] for c in row.lexeme]
    tgt = [BOS] + [ix[c] for c in row.form] + [EOS]
    return (src, tgt)


def batches(rows, bs, shuffle):
    rows = list(rows)
    if shuffle:
        random.shuffle(rows)
    for i in range(0, len(rows), bs):
        b = rows[i : i + bs]
        S = max((len(s) for s, _ in b))
        T = max((len(t) for _, t in b))
        src = torch.tensor([s + [PAD] * (S - len(s)) for s, _ in b])
        tgt = torch.tensor([t + [PAD] * (T - len(t)) for _, t in b])
        yield (src.to(DEV), tgt.to(DEV))


data = {
    k: [enc(r) for r in df[df.lexeme.isin(s)].itertuples()]
    for k, s in [("train", tr), ("dev", dv), ("test", te)]
}
COPY = len(vocab)
vocab.append("F:COPY")
ix["F:COPY"] = COPY
trforms = list(df[df.lexeme.isin(tr)].form.unique())
lens = [len(w) for w in trforms]
aug = [[COPY] + [ix[c] for c in w] for w in trforms]
for _ in range(a.copy_random):
    aug.append([COPY] + [ix[random.choice(chars)] for _ in range(random.choice(lens))])
data["train_aug"] = data["train"] + [(s, [BOS] + s[1:] + [EOS]) for s in aug]


class M(nn.Module):
    def __init__(self, V, d=96, L=2, h=4, ff=192, drop=0.2, maxlen=128):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=PAD)
        self.pos = nn.Embedding(maxlen, d)
        self.tf = nn.Transformer(d, h, L, L, ff, drop, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, V)
        self.d = d

    def embed(self, x):
        p = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.emb(x) * math.sqrt(self.d) + self.pos(p)

    def forward(self, src, tin):
        m = self.tf.generate_square_subsequent_mask(tin.size(1), device=tin.device)
        h = self.tf(
            self.embed(src),
            self.embed(tin),
            tgt_mask=m,
            src_key_padding_mask=(src == PAD).float().masked_fill(src == PAD, float("-inf")),
            tgt_key_padding_mask=(tin == PAD).float().masked_fill(tin == PAD, float("-inf")),
            memory_key_padding_mask=(src == PAD).float().masked_fill(src == PAD, float("-inf")),
        )
        return self.out(h)


model = M(len(vocab)).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 400))
lossf = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")


def bits_per_form(rows):
    model.eval()
    tot = 0.0
    n = 0
    with torch.no_grad():
        for src, tgt in batches(rows, 256, False):
            lo = model(src, tgt[:, :-1])
            tot += lossf(lo.reshape(-1, lo.size(-1)), tgt[:, 1:].reshape(-1)).item()
            n += src.size(0)
    return tot / n / math.log(2)


best, best_state, bad, t0 = (1000000000.0, None, 0, time.time())
for ep in range(a.epochs):
    model.train()
    for src, tgt in batches(data["train_aug"], 64, True):
        lo = model(src, tgt[:, :-1])
        loss = lossf(lo.reshape(-1, lo.size(-1)), tgt[:, 1:].reshape(-1)) / src.size(0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    dvb = bits_per_form(data["dev"])
    if dvb < best - 0.001:
        best, bad = (dvb, 0)
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            break
model.load_state_dict(best_state)
res = dict(
    table=a.table,
    device=a.device,
    n_dev_lex=len(dv),
    seed=a.seed,
    n_train_lex=len(tr),
    n_test_lex=len(te),
    n_cells=len(cells),
    dev_bits=best,
    test_bits_per_form=bits_per_form(data["test"]),
    epochs=ep + 1,
    secs=round(time.time() - t0, 1),
)
json.dump(res, open(a.out, "w"))
print(json.dumps(res))
