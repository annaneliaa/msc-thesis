"""Fine-tuned DistilBERT baseline on CSCAS. It uses the same setup as cscas.py
and cscas_base.py (temporal split, shared eval subsample), but the model is
DistilBERT instead of a random forest and each row is serialized into one
text string of "Field value" pairs separated by bars.

The text omits the Similarity columns, SignatureID and SCAS for the same
reasons as cscas_base.py. Similarity scores are plain numbers with no
textual content anyway.

The three training pool conditions match the other baselines (random
undersampling, class-weighted, guided by CSCAS), so a run is N_SEEDS x 3
fine-tuning runs. Fine-tuning needs an explicit weighted cross-entropy loss
(WeightedLossTrainer) instead of sklearn's class_weight. It is only built
for the class-weighted condition, since the other pools are already
balanced.

CLASS_WEIGHTED_POOL_CAP, or the CSCAS_CLASS_WEIGHTED_POOL_CAP environment
variable, bounds the class-weighted pool. Uncapped, the full 139,532-row pool
takes over an hour per seed.

Evaluation uses the shared frozen eval subsample (_sampling.get_cscas_eval_subsample)
and, in a second pass with the same fitted model, the full 1.255M-row test set.

Run from src/thesis/baselines with python cscas_bert.py, because the
data path is relative to the working directory. Set QUICK_SANITY_CHECK = True
for a cheap 1-seed smoke run before the full sweep.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from thesis.baselines._cscas_schema import force_recompute
from thesis.baselines._results import results_exist, save_baseline_results
from thesis.baselines._sampling import (
    class_weighted_pool,
    get_cscas_eval_subsample,
    guided_by_cscas_pool,
    random_undersample_pool,
)

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256  # bump if you see truncation warnings
N_SEEDS = 5  # same seed count as the RF/LogReg/XGBoost baselines
BATCH_SIZE = 8
NUM_EPOCHS = 3
VAL_FRAC_WITHIN_POOL = 0.15  # stratified carve-out from the training pool for model selection, not the final eval set
# Both can be set through environment variables, CSCAS_CLASS_WEIGHTED_POOL_CAP
# and CSCAS_QUICK_SANITY_CHECK, so a batch run needs no edits.
_cap_env = os.environ.get("CSCAS_CLASS_WEIGHTED_POOL_CAP")
CLASS_WEIGHTED_POOL_CAP = (
    int(_cap_env) if _cap_env else None
)  # size still to be decided, see module docstring

# Random and guided pools are small (about 3,530 rows). Turn this on for a
# cheap 1-seed run that is not saved.
QUICK_SANITY_CHECK = os.environ.get("CSCAS_QUICK_SANITY_CHECK", "1") == "1"
QUICK_SEEDS = 1

# Require an accelerator before loading the 1.4M-row CSV. A CPU-only full
# test prediction takes about 4h45m per seed and condition, so fail early.
device = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print(f"Using device: {device}")
if device == "cpu":
    print(
        "[abort] No GPU (CUDA/MPS) detected -- refusing to fine-tune "
        "DistilBERT on CPU. Fix GPU access (see NVML/nvidia-smi inside the "
        "container) and re-run."
    )
    raise SystemExit(1)

# 1) Load and sort dataset

df = pd.read_csv("../../../data/cscas/dataset-labeled-anon-ip.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# 2) Verify dataset against paper's numbers
assert len(df) == 1_395_324, f"got {len(df)}"
assert df["Label"].sum() == 20_952, f"got {df['Label'].sum()}"
assert df["SCAS"].sum() == 72_672, f"got {df['SCAS'].sum()}"

# 3) Split by timestamp, with the same boundary as cscas.py and cscas_base.py.
split_time = pd.Timestamp("2022-01-26 06:23:21+02:00")

train = df[df["Timestamp"] <= split_time].copy()
test = df[df["Timestamp"] > split_time].copy()

assert len(train) == 139_532, f"got {len(train)}"
assert len(test) == 1_255_792, f"got {len(test)}"
assert train["Label"].sum() == 1_765, f"got {train['Label'].sum()}"
assert test["Label"].sum() == 19_187, f"got {test['Label'].sum()}"

# 4) Fields serialized into text. Timestamp, Label, ExtIP, IntIP, SignatureID,
# SCAS and the Similarity columns are left out.
DROP_COLS = ["Timestamp", "Label", "ExtIP", "IntIP", "SignatureID", "SCAS"]
TEXT_FIELD_COLS = [
    c for c in df.columns if c not in DROP_COLS and not c.endswith("Similarity")
]
assert (
    len(TEXT_FIELD_COLS) == 6
), (
    f"got {len(TEXT_FIELD_COLS)}"
)  # SignatureText, SignatureMatchesPerDay, AlertCount, Proto, ExtPort, IntPort
print(f"Fields serialized into text: {len(TEXT_FIELD_COLS)}")
print(TEXT_FIELD_COLS)

if (
    not QUICK_SANITY_CHECK
    and not force_recompute()
    and all(results_exist(n) for n in ("cscas_bert", "cscas_bert_fulltest"))
):
    print(
        "[skip] cscas_bert + cscas_bert_fulltest already exist (CSCAS_FORCE=1 to re-run)."
    )
    raise SystemExit(0)


def build_text_column(frame: pd.DataFrame) -> pd.Series:
    """Serialize every TEXT_FIELD_COLS field into one string per row. SignatureText
    goes first because it is the natural language and survives truncation by
    MAX_LENGTH. Vectorized, since the test set has 1.25M rows.
    """
    parts = ["SignatureText: " + frame["SignatureText"].astype(str)]
    for col in TEXT_FIELD_COLS:
        if col == "SignatureText":
            continue
        parts.append(f"{col}: " + frame[col].astype(str))
    text = parts[0]
    for p in parts[1:]:
        text = text.str.cat(p, sep=" | ")
    return text


# 5) Prepare both test sets once, outside the seed loop. The subsample is the
# shared frozen 20k rows. The full test set is the paper protocol and costs one
# extra predict() per seed.
eval_df = get_cscas_eval_subsample(test)
EVAL_FRAMES = {"subsample": eval_df, "fulltest": test}
print(
    f"Evaluating on: subsample ({len(eval_df)} rows, {int(eval_df['Label'].sum())} pos)"
    f"  +  full test ({len(test)} rows, {int(test['Label'].sum())} pos)"
)

_eval_ds_base = {
    ek: Dataset.from_pandas(
        pd.DataFrame(
            {
                "text": build_text_column(frame),
                "label": frame["Label"].astype(int).values,
            }
        ),
        preserve_index=False,
    )
    for ek, frame in EVAL_FRAMES.items()
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(ds: Dataset) -> Dataset:
    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    ds = ds.map(_tok, batched=True, remove_columns=["text"])
    ds.set_format("torch")
    return ds


print("Tokenizing eval sets (subsample + full test)...")
eval_ds = {ek: tokenize(ds) for ek, ds in _eval_ds_base.items()}
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    p = precision_score(labels, preds, zero_division=0)
    r = recall_score(labels, preds, zero_division=0)
    f = f1_score(labels, preds, zero_division=0)
    return {"precision": p, "recall": r, "f1": f}


class WeightedLossTrainer(Trainer):
    """Trainer with a cross-entropy loss weighted by the pool's class balance. It is
    the fine-tuning analog of sklearn's class_weight="balanced".
    """

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = (
            self.class_weights.to(logits.device)
            if self.class_weights is not None
            else None
        )
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def run_seed(
    pool: pd.DataFrame,
    seed: int,
    class_weights: torch.Tensor | None,
    condition: str,
) -> dict[str, dict[str, float]]:
    """Fine-tune DistilBERT from scratch on `pool` and evaluate the fitted model on
    both eval sets. Returns precision, recall and f1 per eval set for one seed.
    """
    t_start = time.time()
    pool_df = pd.DataFrame(
        {"text": build_text_column(pool), "label": pool["Label"].astype(int).values}
    )
    train_part, val_part = train_test_split(
        pool_df,
        test_size=VAL_FRAC_WITHIN_POOL,
        stratify=pool_df["label"],
        random_state=seed,
    )

    train_ds = tokenize(Dataset.from_pandas(train_part, preserve_index=False))
    val_ds = tokenize(Dataset.from_pandas(val_part, preserve_index=False))

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir=f"/tmp/cscas_bert_{condition}_seed{seed}",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=2e-5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        seed=seed,
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    t_train_done = time.time()
    trainer.train()
    t_fit = time.time()

    out: dict[str, dict[str, float]] = {}
    for ek, ds in eval_ds.items():
        res = trainer.predict(ds)
        preds = np.argmax(res.predictions, axis=1)
        labels = res.label_ids
        out[ek] = {
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "f1": f1_score(labels, preds, zero_division=0),
        }
    t_predict = time.time()

    print(
        f"    [timing] setup={t_train_done - t_start:.1f}s "
        f"fit={t_fit - t_train_done:.1f}s "
        f"test_inference={t_predict - t_fit:.1f}s "
        f"({', '.join(f'{ek}={len(ds)}' for ek, ds in eval_ds.items())} eval rows)"
    )

    return out


def class_weights_tensor(pool: pd.DataFrame, label_col: str = "Label") -> torch.Tensor:
    weights = compute_class_weight(
        "balanced", classes=np.array([0, 1]), y=pool[label_col].values
    )
    return torch.tensor(weights, dtype=torch.float)


SEEDS_TO_RUN = range(QUICK_SEEDS) if QUICK_SANITY_CHECK else range(N_SEEDS)

# 7) Three pool conditions, built with POOL_BUILDERS as in cscas_base.py.
important = train[train["Label"] == 1]

POOL_BUILDERS = {
    "random": lambda seed: random_undersample_pool(train, important, seed),
    "class_weighted": lambda seed: class_weighted_pool(
        train, seed=seed, cap=CLASS_WEIGHTED_POOL_CAP
    ),
    "guided": lambda seed: guided_by_cscas_pool(train, important, seed),
}

# results[eval_set][condition] -> list of per-seed metric dicts
results: dict[str, dict[str, list[dict[str, float]]]] = {
    ek: {name: [] for name in POOL_BUILDERS} for ek in EVAL_FRAMES
}

for condition, build_pool in POOL_BUILDERS.items():
    print(f"\n=== {condition} (BERT, reduced fields as text) ===")

    for seed in SEEDS_TO_RUN:
        pool, extra_kwargs = build_pool(seed)
        weights = (
            class_weights_tensor(pool)
            if extra_kwargs.get("class_weight") == "balanced"
            else None
        )

        per_eval = run_seed(pool, seed, class_weights=weights, condition=condition)
        for ek, m in per_eval.items():
            results[ek][condition].append(m)
        print(
            "  seed={}: {}".format(
                seed,
                "  |  ".join(f"{ek} F1={m['f1']:.3f}" for ek, m in per_eval.items()),
            )
        )

    for ek in EVAL_FRAMES:
        avg = pd.DataFrame(results[ek][condition]).mean()
        print(
            f"  AVERAGE [{ek}]: P={avg.precision:.3f} R={avg.recall:.3f} F1={avg.f1:.3f}"
        )

if QUICK_SANITY_CHECK:
    print(
        f"\n[QUICK_SANITY_CHECK] Numbers above are from {QUICK_SEEDS} seed(s) -- "
        f"smoke-test only, NOT comparable to the real {N_SEEDS}-seed average. "
        "Set QUICK_SANITY_CHECK=False for real numbers."
    )
    print(
        "[QUICK_SANITY_CHECK] Not saving results -- these numbers are smoke-test only."
    )
else:
    for ek in EVAL_FRAMES:
        save_baseline_results(
            name="cscas_bert" if ek == "subsample" else "cscas_bert_fulltest",
            description=(
                "6 reduced fields (no SignatureID/SCAS/Similarity) serialized to "
                "text, fine-tuned DistilBERT, all three training-pool conditions "
                "(random undersampling, class-weighted, guided by CSCAS), "
                "evaluated on the "
                f"{'shared 20k eval subsample' if ek == 'subsample' else 'full 1.26M-row test set'}"
            ),
            results=results[ek],
        )
