"""
Phase 5 — Fine-tune mT5-small for French -> Wolof (designed for a Kaggle GPU notebook).

Same data files, same checkpoint-selection rule (best dev chrF++, greedy, early stopping
patience 3) and same final decoding (beam 5) as the from-scratch models.

At the end it writes beam-5 translations of every evaluation set, so all three models
are scored later by one shared scoring script:
    <out>/<run>/hyps/{dev,test,mafand_test,flores_devtest}.txt
    <out>/<run>/summary.json
    <out>/<run>/best_model/          (the fine-tuned model)

Kaggle usage (in a notebook cell), with 2 GPUs via DistributedDataParallel:
    !pip install -q sacrebleu
    !PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 \
        $(find /kaggle/input -name train_mt5.py | head -1) --data-dir /kaggle/input \
        --train-file train_clean_25.jsonl --run-name mt5_clean25

Why torchrun (DDP) and not plain python: with plain python on 2 GPUs the Trainer uses
DataParallel, which copies every output (B x T x 250k vocabulary scores) onto GPU 0 and
runs out of memory. With DDP each GPU computes its own loss; only gradients are shared.
"""

import argparse
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

EVAL_SETS = ["dev", "test", "mafand_test", "flores_devtest"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def find(data_dir: Path, name: str) -> Path:
    """Find a file anywhere under data_dir (Kaggle may nest uploaded folders)."""
    hits = sorted(data_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {data_dir}. Run `!ls -R {data_dir}` to check.")
    return hits[0]


def compat_kwargs(cls, **kwargs):
    """Keep only arguments this installed Transformers version accepts
    (names changed between versions, e.g. evaluation_strategy -> eval_strategy)."""
    params = inspect.signature(cls.__init__).parameters
    if "eval_strategy" not in params and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {k: v for k, v in kwargs.items() if k in params}


@torch.no_grad()
def translate(model, tok, sources, batch_size, beams, device):
    """Beam-search translation, batched by length; output keeps the input order.
    Max output length per batch = 1.5 x longest source + 10 tokens (same rule as our models)."""
    model.eval()
    enc = [tok(s, truncation=True, max_length=256)["input_ids"] for s in sources]
    order = sorted(range(len(sources)), key=lambda i: len(enc[i]))
    out = [None] * len(sources)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt").to(device)
        max_new = int(1.5 * batch["input_ids"].shape[1] + 10)
        gen = model.generate(**batch, num_beams=beams, max_new_tokens=max_new,
                             length_penalty=1.0, early_stopping=True)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-file", default="train_clean_100.jsonl")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--model-name", default="google/mt5-small")
    ap.add_argument("--epochs", type=int, default=15, help="cap only; early stopping should end the run")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=8, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch x grad_accum x n_gpus")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=16,
                    help="per GPU, Trainer dev evaluation (computes full-vocabulary loss: memory heavy)")
    ap.add_argument("--gen-batch", type=int, default=32, help="final beam-search translation batch")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-train", type=int, default=0, help="debug: use only the first N training pairs")
    ap.add_argument("--delete-checkpoints", action="store_true",
                    help="delete checkpoints/ at the end (after translations are saved) to free disk space")
    ap.add_argument("--no-save-model", action="store_true", help="do not keep best_model/ (~1.2 GB)")
    a = ap.parse_args()

    set_seed(a.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    is_main = int(os.environ.get("RANK", 0)) == 0
    log = print if is_main else (lambda *x, **k: None)     # only process 0 prints
    data_dir = Path(a.data_dir)
    run_dir = Path(a.out_dir) / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    log(f"device={device}  gpus_visible={torch.cuda.device_count()}  processes={world}  "
        f"effective_batch={a.batch * a.grad_accum * world}")

    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_name)
    n_total = sum(p.numel() for p in model.parameters())
    # input embedding + output layer; counted once if they are the same (tied) matrix
    emb_mats = {id(m.weight): m.weight for m in (model.get_input_embeddings(), model.get_output_embeddings())}
    n_emb = sum(w.numel() for w in emb_mats.values())
    log(f"params total={n_total:,}  embedding+lm_head={n_emb:,}  non_embedding={n_total - n_emb:,}")

    train_rows = read_jsonl(find(data_dir, a.train_file))
    if a.max_train:
        train_rows = train_rows[: a.max_train]
    dev_rows = read_jsonl(find(data_dir, "dev.jsonl"))
    dev_refs = [r["wo"] for r in dev_rows]          # original reference strings, never re-decoded

    def encode(batch):
        x = tok(batch["fr"], max_length=a.max_len, truncation=True)
        x["labels"] = tok(text_target=batch["wo"], max_length=a.max_len, truncation=True)["input_ids"]
        return x

    cols = ["fr", "wo"]
    train_ds = Dataset.from_list([{k: r[k] for k in cols} for r in train_rows]).map(
        encode, batched=True, remove_columns=cols)
    dev_ds = Dataset.from_list([{k: r[k] for k in cols} for r in dev_rows]).map(
        encode, batched=True, remove_columns=cols)

    def compute_metrics(eval_pred):
        preds = eval_pred.predictions
        preds = preds[0] if isinstance(preds, tuple) else preds
        preds = np.where(preds < 0, tok.pad_token_id, preds)        # -100 padding -> pad id
        hyps = [h.strip() for h in tok.batch_decode(preds, skip_special_tokens=True)]
        return {"chrf": sacrebleu.corpus_chrf(hyps, [dev_refs], word_order=2).score,
                "bleu": sacrebleu.corpus_bleu(hyps, [dev_refs]).score}

    args = Seq2SeqTrainingArguments(**compat_kwargs(
        Seq2SeqTrainingArguments,
        output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
        save_total_limit=2,
        predict_with_generate=True, generation_num_beams=1,        # greedy on dev, like our models
        generation_max_length=int(1.5 * a.max_len + 10),
        learning_rate=a.lr, lr_scheduler_type="linear", warmup_steps=a.warmup, weight_decay=0.01,
        optim="adamw_torch",
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.eval_batch,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, group_by_length=True,
        fp16=False, bf16=False,                                     # mT5 is unstable in fp16
        logging_steps=100, report_to="none", seed=a.seed, dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
    ))
    trainer = Seq2SeqTrainer(**compat_kwargs(
        Seq2SeqTrainer,
        model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)],
        tokenizer=tok, processing_class=tok,                        # whichever this version accepts
    ))

    # On Kaggle with torchrun this must say world_size=2. If it says 1, the two GPUs are NOT
    # working together: stop the run and tell me.
    log(f"Trainer world_size={trainer.args.world_size}  parallel_mode={trainer.args.parallel_mode}")
    if world > 1 and trainer.args.world_size != world and torch.cuda.is_available():
        raise RuntimeError(f"torchrun started {world} processes but the Trainer sees world_size="
                           f"{trainer.args.world_size}: the GPUs are not working together. "
                           f"Run with one GPU instead (plain `python`, add --batch 8 --grad-accum 4).")
    last = get_last_checkpoint(str(run_dir / "checkpoints")) if (run_dir / "checkpoints").exists() else None
    if last:
        log(f"Resuming from {last}")
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    train_hours = (time.time() - t0) / 3600

    if not a.no_save_model:
        trainer.save_model(str(run_dir / "best_model"))    # every process calls it; Trainer writes once
    if not is_main:
        return                                              # translation + summary: rank 0 only
    if not a.no_save_model:
        tok.save_pretrained(str(run_dir / "best_model"))
    history = [h for h in trainer.state.log_history if "eval_chrf" in h]
    best_chrf = max((h["eval_chrf"] for h in history), default=None)

    # Final translations with beam search, for the shared scoring script
    model = trainer.model.to(device)
    (run_dir / "hyps").mkdir(exist_ok=True)
    for name in EVAL_SETS:
        try:
            rows = read_jsonl(find(data_dir, f"{name}.jsonl"))
        except FileNotFoundError as e:
            print(f"  skip {name}: {e}")
            continue
        t1 = time.time()
        hyps = translate(model, tok, [r["fr"] for r in rows], a.gen_batch, a.beams, device)
        (run_dir / "hyps" / f"{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"  translated {name}: {len(hyps)} sentences in {time.time() - t1:.0f}s")

    summary = {
        "run": a.run_name, "train_file": a.train_file, "train_pairs": len(train_rows),
        "best_dev_chrf_greedy": best_chrf, "epochs_run": len(history),
        "train_hours_wallclock": round(train_hours, 3),
        "train_runtime_sec": result.metrics.get("train_runtime"),
        "gpus": torch.cuda.device_count(), "processes": world,
        "effective_batch": a.batch * a.grad_accum * world,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params_total": n_total, "params_embedding": n_emb, "seed": a.seed,
        "args": vars(a), "dev_history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("args", "dev_history")}, indent=2))
    if a.delete_checkpoints:
        import shutil
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
        print("Deleted checkpoints/ (translations and summary are kept).")


if __name__ == "__main__":
    main()
