"""
Shared training loop for the from-scratch models.

    python -m src.train --config configs/lstm.yaml --run-name lstm_clean100
    python -m src.train --config configs/lstm.yaml --run-name lstm_clean25 --train data/final/train_clean_25.jsonl
    python -m src.train --config configs/lstm.yaml --run-name lstm_clean100 --resume     # after an interruption
    python -m src.train --config configs/lstm.yaml --run-name debug --overfit 20          # sanity check

Each run writes to experiments/<run-name>/:
    config.yaml   exact settings used        log.jsonl   one line per evaluation
    best.pt       best dev chrF checkpoint   last.pt     latest state (for --resume)
    dev_hyp.txt   dev translations of the best checkpoint
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import sacrebleu
import sentencepiece as spm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from src.data import PAD_ID, TokenBatchSampler, TranslationDataset, collate
from src.decode import translate
from src.models import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if "embedding" in n)
    return {"total": total, "embedding": emb, "non_embedding": total - emb}


def make_scheduler(opt, cfg):
    if cfg["scheduler"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    if cfg["scheduler"] == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    if cfg["scheduler"] == "inverse_sqrt":         # linear warmup, then 1/sqrt(step) decay
        w = max(1, cfg["warmup_steps"])
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / w, math.sqrt(w / (s + 1))))
    raise ValueError(cfg["scheduler"])


@torch.no_grad()
def evaluate(model, loader, sp, refs, device, cfg_eval, loss_fn):
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for b in loader:
        logits = model(b["src"].to(device), b["src_lens"].to(device), b["tgt_in"].to(device))
        tgt = b["tgt_out"].to(device)
        n = (tgt != PAD_ID).sum().item()
        tot_loss += loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).item() * n
        tot_tok += n
    max_len = lambda s: int(cfg_eval["max_len_a"] * s + cfg_eval["max_len_b"])
    hyp_ids = translate(model, loader, device, max_len, method="greedy")
    hyps = [sp.decode(h) for h in hyp_ids]
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score      # chrF++
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return {"dev_loss": tot_loss / max(1, tot_tok), "dev_chrf": chrf, "dev_bleu": bleu}, hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--train", help="override data.train")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overfit", type=int, default=0, help="train AND evaluate on the first N training pairs")
    ap.add_argument("--device", help="force cpu / mps / cuda")
    ap.add_argument("--seed", type=int, help="override seed (weight init + batch order only; data subsets are fixed)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.train:
        cfg["data"]["train"] = args.train
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.overfit:   # tiny data = 1 step per epoch: train long, never stop early, constant lr
        cfg["train"].update(max_epochs=300, patience=10**9, log_every=50, scheduler="constant")
    run_dir = Path("experiments") / args.run_name
    if (run_dir / "DONE").exists():
        print(f"{run_dir} already finished (DONE file present). Skipping.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume or not (run_dir / "config.yaml").exists():
        yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"), sort_keys=False)

    set_seed(cfg["seed"])
    device = torch.device(args.device) if args.device else pick_device()
    sp = spm.SentencePieceProcessor(model_file=cfg["data"]["spm"])

    train_ds = TranslationDataset(cfg["data"]["train"], sp)
    dev_ds = TranslationDataset(cfg["data"]["dev"], sp)
    if args.overfit:
        train_ds = Subset(train_ds, range(args.overfit))
        train_ds.rows = [train_ds.dataset.rows[i] for i in range(args.overfit)]
        dev_ds = train_ds
    elif cfg["eval"]["dev_max_sentences"]:
        n = cfg["eval"]["dev_max_sentences"]
        dev_ds = Subset(dev_ds, range(n)); dev_ds.rows = dev_ds.dataset.rows[:n]
    dev_refs = [r["wo"] for r in dev_ds.rows]

    d = cfg["data"]
    train_sampler = TokenBatchSampler(train_ds, d["max_tokens"], d["max_sentences"], shuffle=True, seed=cfg["seed"])
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_sampler=TokenBatchSampler(dev_ds, d["max_tokens"], d["max_sentences"],
                                                                   shuffle=False), collate_fn=collate)

    m = dict(cfg["model"]); name = m.pop("name")
    model = build_model(name, sp.get_piece_size(), **m).to(device)
    t = cfg["train"]
    # defaults = PyTorch defaults, so configs without betas/eps (the LSTM) behave exactly as before
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"],
                           betas=tuple(t.get("betas", (0.9, 0.999))), eps=t.get("eps", 1e-8))
    sched = make_scheduler(opt, t)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=t["label_smoothing"])

    start_epoch, step, best, bad_epochs, train_sec = 0, 0, -1.0, 0, 0.0
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step, best, bad_epochs = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad_epochs"]
        train_sec = ck.get("train_sec", 0.0)
        print(f"Resumed from epoch {ck['epoch']} (best dev chrF++ {best:.2f})")

    params = count_params(model)
    print(f"device={device}  params={params}  train={len(train_ds)}  dev={len(dev_ds)}  "
          f"batches/epoch={len(train_sampler)}")
    log = open(run_dir / "log.jsonl", "a")
    t0 = time.time()

    for epoch in range(start_epoch, t["max_epochs"]):
        model.train()
        train_sampler.set_epoch(epoch)
        run_loss, run_tok, tok_t0 = 0.0, 0, time.time()
        epoch_t0 = time.time()
        for b in train_loader:
            src, lens = b["src"].to(device), b["src_lens"].to(device)
            tgt_in, tgt_out = b["tgt_in"].to(device), b["tgt_out"].to(device)
            logits = model(src, lens, tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip_grad"])
            opt.step()
            if t["scheduler"] != "plateau":
                sched.step()
            step += 1
            n = (tgt_out != PAD_ID).sum().item()
            run_loss += loss.item() * n; run_tok += n
            if step % t["log_every"] == 0:
                el = time.time() - tok_t0
                print(f"ep {epoch} step {step} loss {run_loss / run_tok:.3f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {run_tok / el:.0f} tgt-tok/s")
                run_loss, run_tok, tok_t0 = 0.0, 0, time.time()

        epoch_sec = time.time() - epoch_t0          # training loop only (no evaluation)
        train_sec += epoch_sec
        metrics, hyps = evaluate(model, dev_loader, sp, dev_refs, device, cfg["eval"], loss_fn)
        if t["scheduler"] == "plateau":
            sched.step(metrics["dev_chrf"])
        improved = metrics["dev_chrf"] > best
        if improved:
            best, bad_epochs = metrics["dev_chrf"], 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "params": params},
                       run_dir / "best.pt")
            (run_dir / "dev_hyp.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        elif step >= t.get("warmup_steps", 0):
            # Only count non-improving epochs after warmup: while the learning rate is still
            # ramping up, a stalled dev score says nothing about convergence.
            # (LSTM: warmup_steps = 0, so behaviour is unchanged.)
            bad_epochs += 1
        hours = (time.time() - t0) / 3600
        rec = {"epoch": epoch, "step": step, **{k: round(v, 4) for k, v in metrics.items()},
               "best_chrf": round(best, 4), "hours_this_session": round(hours, 3),
               "epoch_sec": round(epoch_sec, 1), "train_hours_total": round(train_sec / 3600, 4),
               "lr": opt.param_groups[0]["lr"]}
        print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
        print("  sample:", dev_ds.rows[0]["fr"], "\n  ->    ", hyps[0])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "bad_epochs": bad_epochs,
                    "train_sec": train_sec},
                   run_dir / "last.pt")
        if bad_epochs >= t["patience"]:
            stop_reason = "early_stopping"; print("Early stopping."); break
        if hours >= t["max_hours"]:
            stop_reason = "max_hours"; print("Reached max_hours."); break
    else:
        stop_reason = "max_epochs"

    summary = {"best_dev_chrf": best, "stop_reason": stop_reason, "epochs_run": epoch + 1,
               "steps": step, "train_hours": round(train_sec / 3600, 4), "params": params, "seed": cfg["seed"]}
    (run_dir / "DONE").write_text(json.dumps(summary, indent=2))
    print(f"Done ({stop_reason}). Best dev chrF++ = {best:.2f}. Checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
