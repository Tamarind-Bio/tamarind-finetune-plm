"""Vendored from tamarind-utils run_scripts/plm_utils.py @ 902329d6f (the built-in plm-finetune / plm-inference tools).

Faithful port. The edits, each marked "Tamarind-Bio/tamarind-finetune-plm:" below:
  * no os.chdir to /home/ubuntu; the checkpoint scratch dir moved to /tmp (PLM_CHECKPOINT_DIR overrides);
  * matplotlib import dropped (unused here);
  * the models-bucket staging helper replaced by the HF cache baked into the image (HF_HUB_OFFLINE=1);
  * train_per_protein: `extra_callbacks` (the Tamarind reporting callback), training loss logged ten times per
    epoch instead of once (tracking only; evaluation and checkpoint selection are unchanged), and a refusal of
    deepspeed=True (the built-in referenced a `ds_config` that is not defined in this module, so it failed);
  * compute_metrics also returns `score`: Spearman for regression, balanced accuracy for classification, which is
    exactly the metric the built-in selected the best epoch by, so one objective (`val/score`) covers both tasks;
    `metric_for_best_model` is now `score`. It differs from the built-in only where Spearman is undefined (NaN): a
    single-row validation set (3 to 5 unique sequences), constant validation labels, or constant predictions, where `score`
    is the negative RMSE (data_prep.selection_score).
"""
import os
import os.path
import math


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from torch.utils.data import DataLoader

import re
import shutil
import numpy as np
import pandas as pd
import copy
import functools

import transformers, datasets
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.t5.modeling_t5 import T5Config, T5PreTrainedModel, T5Stack
from transformers.utils.model_parallel_utils import assert_device_map, get_device_map
from transformers import T5EncoderModel, T5Tokenizer
from transformers import EsmModel, AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback, set_seed

import peft
from peft import get_peft_config, PeftModel, PeftConfig, inject_adapter_in_model, LoraConfig

from datasets import Dataset

from tqdm import tqdm
import random

from scipy import stats
from data_prep import normalize_residues, selection_score  # Tamarind-Bio/tamarind-finetune-plm: the shared rules
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)


# Where the HF Trainer writes its per-epoch checkpoints. Deliberately NOT under
# /home/ubuntu/out: the worker uploads and zips everything in out/, and each checkpoint
# is the WHOLE model (model.safetensors, 2.6 GB in a staging run) plus optimizer state,
# even though only the LoRA/head weights change. Two of them (save_total_limit=2)
# made a small staging run upload 5.3 GB and spend ~15 min zipping it, for files no
# consumer reads: the registered artifact is out/model.pth (save_model below) and the
# website's loss curve is out/history.json. The checkpoints are only needed DURING
# train(), where load_best_model_at_end reloads the best one.
# Tamarind-Bio/tamarind-finetune-plm: /tmp, not /home/ubuntu (no persistent home on a custom-tool pod).
CHECKPOINT_DIR = os.environ.get("PLM_CHECKPOINT_DIR", "/tmp/plm_finetune_checkpoints")

class ClassConfig:
    def __init__(self, dropout=0.2, num_labels=1):
        self.dropout_rate = dropout
        self.num_labels = num_labels

class T5EncoderClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config, class_config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(class_config.dropout_rate)
        self.out_proj = nn.Linear(config.hidden_size, class_config.num_labels)

    def forward(self, hidden_states):

        hidden_states =  torch.mean(hidden_states,dim=1)  # avg embedding

        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = torch.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        return hidden_states

class T5EncoderForSimpleSequenceClassification(T5PreTrainedModel):

    def __init__(self, config: T5Config, class_config):
        super().__init__(config)
        self.num_labels = class_config.num_labels
        self.config = config

        self.shared = nn.Embedding(config.vocab_size, config.d_model)

        encoder_config = copy.deepcopy(config)
        encoder_config.use_cache = False
        encoder_config.is_encoder_decoder = False
        self.encoder = T5Stack(encoder_config, self.shared)

        self.dropout = nn.Dropout(class_config.dropout_rate) 
        self.classifier = T5EncoderClassificationHead(config, class_config)

        # Initialize weights and apply final processing
        self.post_init()

        # Model parallel
        self.model_parallel = False
        self.device_map = None

    def parallelize(self, device_map=None):
        self.device_map = (
            get_device_map(len(self.encoder.block), range(torch.cuda.device_count()))
            if device_map is None
            else device_map
        )
        assert_device_map(self.device_map, len(self.encoder.block))
        self.encoder.parallelize(self.device_map)
        self.classifier = self.classifier.to(self.encoder.first_device)
        self.model_parallel = True

    def deparallelize(self):
        self.encoder.deparallelize()
        self.encoder = self.encoder.to("cpu")
        self.model_parallel = False
        self.device_map = None
        torch.cuda.empty_cache()

    def get_input_embeddings(self):
        return self.shared

    def set_input_embeddings(self, new_embeddings):
        self.shared = new_embeddings
        self.encoder.set_input_embeddings(new_embeddings)

    def get_encoder(self):
        return self.encoder

    def _prune_heads(self, heads_to_prune):
        """
        Prunes heads of the model. heads_to_prune: dict of {layer_num: list of heads to prune in this layer} See base
        class PreTrainedModel
        """
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.classifier(hidden_states)

        loss = None
        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                    print("chose single label classification")
                else:
                    self.config.problem_type = "multi_label_classification"
                    print("chose multi label classification")

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)
        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

def _staged_dir(repo_id):
    """Tamarind-Bio/tamarind-finetune-plm: tool pods have no network, so a repo id resolves from the HF cache
    baked into the image (HF_HOME, HF_HUB_OFFLINE=1). Kept as a function so the call sites are unchanged."""
    return repo_id


def load_T5_model(checkpoint, num_labels, half_precision, full=False, deepspeed=True, dropout=0.2, lora_r=4, lora_alpha=1):

    # Load model and tokenizer

    if "ankh" in checkpoint :
        model = T5EncoderModel.from_pretrained(checkpoint, use_safetensors=True)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    elif "prot_t5" in checkpoint:
        # possible to load the half precision model (thanks to @pawel-rezo for pointing that out)
        if half_precision and deepspeed :
            # This branch loads a DIFFERENT repo than `checkpoint` (the pre-encoded
            # half-precision encoder). huggingface.co is blocked, so resolve it to its
            # staged copy rather than passing the Hub id through.
            _half_enc = _staged_dir("Rostlab/prot_t5_xl_half_uniref50-enc")
            tokenizer = T5Tokenizer.from_pretrained(_half_enc, do_lower_case=False)
            model = T5EncoderModel.from_pretrained(_half_enc, torch_dtype=torch.float16, use_safetensors=True)#.to(torch.device('cuda')
        else:
            model = T5EncoderModel.from_pretrained(checkpoint, use_safetensors=True)
            tokenizer = T5Tokenizer.from_pretrained(checkpoint)

    elif "ProstT5" in checkpoint:
        if half_precision and deepspeed:
            tokenizer = T5Tokenizer.from_pretrained(checkpoint, do_lower_case=False)
            model = T5EncoderModel.from_pretrained(checkpoint, torch_dtype=torch.float16, use_safetensors=True)#.to(torch.device('cuda')
        else:
            model = T5EncoderModel.from_pretrained(checkpoint, use_safetensors=True)
            tokenizer = T5Tokenizer.from_pretrained(checkpoint)


    # Create new Classifier model with PT5 dimensions
    class_config=ClassConfig(dropout=dropout, num_labels=num_labels)
    class_model=T5EncoderForSimpleSequenceClassification(model.config,class_config)
    
    # Set encoder and embedding weights to checkpoint weights
    class_model.shared=model.shared
    class_model.encoder=model.encoder    
    
    # Delete the checkpoint model
    model = class_model
    del class_model
    
    if full == True:
        return model, tokenizer 
    
    # Print number of trainable parameters
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print("T5_Classfier\nTrainable Parameter: "+ str(params))    
 
    # lora modification
    peft_config = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, bias="all", target_modules=["q","k","v","o"]
    )
    
    model = inject_adapter_in_model(peft_config, model)
    
    # Unfreeze the prediction head
    for (param_name, param) in model.classifier.named_parameters():
                param.requires_grad = True    
    
    # Print trainable Parameter          
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print("T5_LoRA_Classfier\nTrainable Parameter: "+ str(params) + "\n")
    
    return model, tokenizer

class _ClsPoolHead(nn.Module):
    """HF EsmClassificationHead does mean-pool over all tokens; this replaces it
    with <cls>-token (position 0) pooling. Same layer shapes so LoRA-adapter
    param names stay valid across a save/load round-trip.

    ESMC-recipe and naity/finetune-esm both use <cls>-pool; on ESM2-650M/Meltome
    it wins ~+0.03 test spearman vs mean-pool at identical compute (canary
    2026-09-24, research/99-synthesis.md).
    """
    def __init__(self, orig, extra_dropout=0.0):
        super().__init__()
        self.dense = orig.dense
        # Keep the original dropout module (HF default 0.0 on ESM); optionally
        # stack an extra dropout for the user-facing `dropout` knob. Two Dropouts
        # in a row multiply their keep-probabilities.
        self.dropout = orig.dropout
        self.extra_dropout = nn.Dropout(extra_dropout) if extra_dropout > 0 else nn.Identity()
        self.out_proj = orig.out_proj

    def forward(self, features, **kwargs):
        x = features[:, 0, :]
        x = self.dropout(x)
        x = self.extra_dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.extra_dropout(x)
        x = self.out_proj(x)
        return x


class _MeanPoolHead(nn.Module):
    """Attention-mask-weighted mean pool over token features.

    Replaces HF's default <cls>-token EsmClassificationHead. Same layer
    shapes/names (dense, out_proj) so LoRA-adapter param names stay valid
    across a save/load round-trip. Paired with `_ClsPoolHead` above: the two
    cover the two paper-reported pool strategies (Schmirler mean-pool vs
    ESMC-recipe <cls>-pool).

    The attention mask is stashed onto `self._mask` by a per-forward wrapper
    installed on the parent model (see `_install_mask_wiring` below). Without
    the wrapper (v1 back-compat callers that skip the pool swap) `_mask` stays
    None and the head falls back to an unmasked mean -- fail-soft, since v1
    inference paths never wrapped this head anyway. HF's classifier signature
    does not expose `attention_mask` directly, so the wrapper is what makes
    training (dynamic padding) and inference (global padding) produce
    identical logits for the same input sequence.
    """
    def __init__(self, orig, extra_dropout=0.0):
        super().__init__()
        self.dense = orig.dense
        self.dropout = orig.dropout  # HF default 0.0
        self.extra_dropout = nn.Dropout(extra_dropout) if extra_dropout > 0 else nn.Identity()
        self.out_proj = orig.out_proj
        self._mask = None  # set per-forward by _install_mask_wiring

    def forward(self, features, **kwargs):
        mask = self._mask
        if mask is not None:
            # features: [B, T, H]; mask: [B, T]. Broadcast-multiply and divide
            # by the true token count so padding positions never contribute.
            m = mask.unsqueeze(-1).to(features.dtype)
            summed = (features * m).sum(dim=1)
            counts = m.sum(dim=1).clamp(min=1)
            x = summed / counts
        else:
            x = features.mean(dim=1)
        x = self.dropout(x)
        x = self.extra_dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.extra_dropout(x)
        x = self.out_proj(x)
        return x


def _install_mask_wiring(model):
    """Wire the current-batch attention_mask onto model.classifier._mask.

    HF calls `self.classifier(sequence_output)` with no mask, so `_MeanPoolHead`
    would otherwise fall back to unmasked mean. Wrapping `model.forward` reads
    the mask from the caller's kwargs and stashes it on the classifier before
    the base forward runs; the stashed value is cleared after so a subsequent
    call without a mask never picks up a stale one. Idempotent: guarded by an
    attribute so a second install (e.g. after LoRA injection replaces
    submodules) is a no-op.
    """
    if getattr(model, "_mean_pool_mask_wired", False):
        return
    orig_forward = model.forward

    # wraps keeps the real signature visible to Trainer's remove_unused_columns.
    @functools.wraps(orig_forward)
    def forward_with_mask_wire(*args, **kwargs):
        mask = kwargs.get("attention_mask")
        head = getattr(model, "classifier", None)
        if mask is not None and isinstance(head, _MeanPoolHead):
            head._mask = mask
        try:
            return orig_forward(*args, **kwargs)
        finally:
            if isinstance(head, _MeanPoolHead):
                head._mask = None

    model.forward = forward_with_mask_wire
    model._mean_pool_mask_wired = True


#load ESM2 models
def load_esm_model(checkpoint, num_labels, half_precision, full=False, deepspeed=True,
                   lora_r=4, lora_alpha=1, lora_bias="all", pool=None, dropout=0.0):
    """Load ESM2 for sequence classification/regression.

    New kwargs (v2, 2026-09-24 — default values match the SHIPPED v1 behavior so
    a call site that predates the v2 refactor rebuilds the exact same model):

    - ``lora_bias`` — passed to peft ``LoraConfig(bias=...)``. Schmirler = "all";
      ESMC-recipe = "none".
    - ``pool`` — ``None`` preserves HF's default ESM classifier (CLS pooling).
      ``"mean"`` swaps to a mean-pool head (Schmirler paper baseline). ``"cls"``
      swaps to a <cls>-token pool with an extra dropout (ESMC-recipe / naity).
      DEFAULT IS ``None``: v1 customer models were trained via this loader with
      no pool swap and no head wiring, so v2 inference reload of a v1 model
      MUST NOT swap the head or the loaded state dict won't match the reloaded
      module structure. v2 training paths pass an explicit ``pool``.
    - ``dropout`` — extra head dropout stacked on the classifier. Applied only
      when a pool swap happens (via _ClsPoolHead or _MeanPoolHead extra dropout).
      On the pool=None path (v1 back-compat) dropout is silently ignored, which
      is what shipped v1 did (the knob was wired only on the T5 path).
    """
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    if half_precision and deepspeed:
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=num_labels, torch_dtype=torch.float16, use_safetensors=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=num_labels, use_safetensors=True)

    # Head-pool swap MUST run before LoRA injection so the classifier's Linear
    # submodules keep their original names — peft binds adapters by name.
    # pool=None (v1 back-compat): PRESERVE HF's original EsmClassificationHead
    # unchanged. Old customer models were trained under this path; a swap here
    # would replace the head module and state_dict names would not match.
    if pool == "cls":
        model.classifier = _ClsPoolHead(model.classifier, extra_dropout=dropout)
    elif pool == "mean":
        model.classifier = _MeanPoolHead(model.classifier, extra_dropout=dropout)
    elif pool is None:
        # v1 back-compat: HF default CLS head, no dropout wiring. Do nothing.
        pass
    else:
        raise ValueError(f"Unknown pool={pool!r} (want 'mean', 'cls', or None)")

    if full == True:
        # _MeanPoolHead needs the per-batch attention_mask (see its docstring).
        # Wire it on the FINAL model handle (post any transformations).
        if pool == "mean":
            _install_mask_wiring(model)
        return model, tokenizer

    peft_config = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, bias=lora_bias,
        target_modules=["query","key","value","dense"]
    )

    model = inject_adapter_in_model(peft_config, model)

    # Unfreeze the prediction head
    for (param_name, param) in model.classifier.named_parameters():
                param.requires_grad = True

    # Install AFTER LoRA injection so the forward wrapper wraps the peft-
    # transformed model.forward (not the pre-injection one, which peft may
    # have replaced). Idempotent by construction.
    if pool == "mean":
        _install_mask_wiring(model)

    return model, tokenizer

# Set random seeds for reproducibility of your trainings run
def set_seeds(s):
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)
    set_seed(s)

# Dataset creation
def create_dataset(tokenizer, seqs, labels, padding=False):
    """Tokenize a batch of sequences into an HF Dataset.

    ``padding`` defaults to False so the Trainer's ``DataCollatorWithPadding``
    pads per-batch (dynamic padding). Global ``padding=True`` here padded every
    sequence to the DATASET max — the audit found a 3.1h run on 8.6k sequences
    at batch=1 driven entirely by that. Inference (which does its own DataLoader
    without a padding collator) passes ``padding=True`` to keep the raw-tensor
    contract for its batch loop.
    """
    tokenized = tokenizer(seqs, max_length=1024, padding=padding, truncation=True)
    dataset = Dataset.from_dict(tokenized)
    dataset = dataset.add_column("labels", labels)

    return dataset
    
#: LoRA / pool presets for the `method` UI selector (v2, 2026-09-24).
#:
#: Both are LoRA methods; they differ only in hyperparameters and the classifier
#: head's pooling strategy. Canary results on FLIP Meltome / ESM2-650M with n=1
#: seed:
#:   schmirler   -> test Spearman 0.661 (paper baseline, current shipping default)
#:   esmc-recipe -> test Spearman 0.695 (+0.034 delta, same compute, same fp16)
#: See research/99-synthesis.md "Canary results (2026-09-24)".
_METHOD_PRESETS = {
    "schmirler":    dict(lora_r=4, lora_alpha=1,  lora_bias="all",  pool="mean"),
    "esmc-recipe":  dict(lora_r=8, lora_alpha=16, lora_bias="none", pool="cls"),
}

# The website dropdown sends display labels, not preset keys.
_METHOD_ALIASES = {
    "schmirler lora": "schmirler",
    "esmc-recipe lora": "esmc-recipe",
    "esmc lora": "esmc-recipe",
}


def _normalize_method(method):
    key = (method or "").strip().lower()
    return _METHOD_ALIASES.get(key, key)


def _resolve_method(method, lora_r_override=None):
    """Return (lora_r, lora_alpha, lora_bias, pool) for a method preset.

    An explicit ``lora_r_override`` (from the UI's advanced knob) replaces the
    preset's rank AND rescales ``lora_alpha`` proportionally so the effective
    LoRA scale (alpha/r) stays constant. This matches esmc-finetune's
    ``alpha = rank * 2`` convention on the esmc-recipe preset.
    """
    method = _normalize_method(method)
    if method not in _METHOD_PRESETS:
        # Unknown method -> fall back to schmirler for backwards compat with jobs
        # that predate the `method` field. Log so it's not silent.
        print(f"[plm-finetune] unknown method={method!r}, falling back to 'schmirler'")
        method = "schmirler"
    preset = dict(_METHOD_PRESETS[method])
    if lora_r_override is not None and lora_r_override != preset["lora_r"]:
        ratio = preset["lora_alpha"] / preset["lora_r"]
        preset["lora_r"] = int(lora_r_override)
        preset["lora_alpha"] = max(1, int(round(lora_r_override * ratio)))
    return preset["lora_r"], preset["lora_alpha"], preset["lora_bias"], preset["pool"]


class _WeightedLossTrainer(Trainer):
    """HF Trainer subclass that applies per-class weights to CrossEntropyLoss.

    Only used for classification when ``useClassWeights=True`` (opt-in in v2 --
    the field defaulted to true briefly during the v2 rollout but flipped to
    false so replayed legacy classification payloads keep their historic
    unweighted-CE behavior; see run_plm-finetune.py env-read for the rationale).
    On the audit-flagged jobs (0.60/0.68/0.88/0.93 majority-class collapse),
    an unweighted CE loss trained the model to always predict the majority
    class — balanced classes are unaffected.
    """
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if self._class_weights is not None:
            w = self._class_weights.to(logits.device)
            loss_fct = CrossEntropyLoss(weight=w)
        else:
            loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _preprocess_sequences(df, checkpoint):
    """Apply the checkpoint-specific input transforms in place."""
    df["sequence"] = normalize_residues(df["sequence"])  # Tamarind-Bio/tamarind-finetune-plm: the one residue rule
    if "Rostlab" in checkpoint:
        df["sequence"] = df.apply(lambda row: " ".join(row["sequence"]), axis=1)
    if "ProstT5" in checkpoint:
        df["sequence"] = df.apply(lambda row: "<AA2fold> " + row["sequence"], axis=1)
    return df


# Main training fuction
def train_per_protein(
        checkpoint,       #model checkpoint

        train_df,         #training data
        valid_df,         #validation data
        test_df=None,     #held-out test data (v2). None => no separate test eval (v1 legacy)
        num_labels = 1,   #1 for regression, >1 for classification

        # effective training batch size is batch * accum
        # we recommend an effective batch size of 8
        batch = 4,        #for training
        accum = 2,        #gradient accumulation

        val_batch = 16,   #batch size for evaluation
        epochs = 10,      #training epochs
        lr = 3e-4,        #recommended learning rate
        seed = 42,        #random seed
        deepspeed = False,#if gpu is large enough disable deepspeed for training speedup
        mixed = True,     #enable mixed precision training
        full = False,     #enable training of the full model (instead of LoRA)
        dropout = 0.2,    #dropout rate for classification head
        gpu = 1,          #gpu selection (1 for first gpu)

        # v2 method-selector knobs (2026-09-24). If ``method`` is passed, it
        # supplies defaults for lora_r/lora_alpha/lora_bias/pool that the
        # named kwargs below then override. Legacy callers that predate v2
        # still work: they pass explicit lora_r/lora_alpha and no method,
        # which routes through the "schmirler" preset silently.
        method = "schmirler",
        lora_r = None,    #LoRA rank (None -> preset default)
        lora_alpha = None,#LoRA alpha (None -> preset default)
        lora_bias = None, #peft LoraConfig bias (None -> preset default)
        pool = None,      #classifier pool: "mean" | "cls" (None -> preset default)

        # v2 classification balanced-metric + class weighting knobs
        class_weights = None,  # torch.Tensor of shape (num_labels,), passed to CrossEntropyLoss

        early_stopping_patience = 5,   #stop training if val metric doesn't improve for N evals
        extra_callbacks = () ):  # Tamarind-Bio/tamarind-finetune-plm: extra TrainerCallbacks (the reporting callback)

    print("Model used:", checkpoint, "\n")

    # Tamarind-Bio/tamarind-finetune-plm: the built-in passed `ds_config`, which is defined in its run script and
    # not in this module, so deepspeed=True raised NameError. DeepSpeed is not offered by this tool.
    if deepspeed:
        raise ValueError("DeepSpeed is not available in this tool")

    # Correct incompatible training settings
    if "ankh" in checkpoint and mixed:
        print("Ankh models do not support mixed precision training!")
        print("switched to FULL PRECISION TRAINING instead")
        mixed = False

    # Set gpu device
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu-1)

    # Set all random seeds
    set_seeds(seed)

    # Resolve method preset -> LoRA hyperparams (with per-arg override).
    preset_r, preset_alpha, preset_bias, preset_pool = _resolve_method(method, lora_r_override=lora_r)
    lora_r_effective = lora_r if lora_r is not None else preset_r
    lora_alpha_effective = lora_alpha if lora_alpha is not None else preset_alpha
    lora_bias_effective = lora_bias if lora_bias is not None else preset_bias
    pool_effective = pool if pool is not None else preset_pool
    print(f"[plm-finetune] method={method} -> r={lora_r_effective} alpha={lora_alpha_effective} "
          f"bias={lora_bias_effective!r} pool={pool_effective!r}")

    # load model
    if "esm" in checkpoint:
        model, tokenizer = load_esm_model(
            checkpoint, num_labels, mixed, full, deepspeed,
            lora_r=lora_r_effective, lora_alpha=lora_alpha_effective,
            lora_bias=lora_bias_effective, pool=pool_effective, dropout=dropout,
        )
    else:
        # T5 branch — method presets don't apply (T5 has different LoRA target
        # module names than ESM). Historical T5 defaults are r=4, alpha=1
        # (matches plm-finetune v1). Uses caller-supplied lora_r/lora_alpha
        # overrides when EXPLICITLY passed, else the historical defaults —
        # NOT the effective values, which the method resolver populated from
        # the esm-only preset (esmc-recipe -> 8/16) and would silently reset
        # T5's adapter shape.
        _r = lora_r if lora_r is not None else 4
        _a = lora_alpha if lora_alpha is not None else 1
        model, tokenizer = load_T5_model(checkpoint, num_labels, mixed, full, deepspeed, dropout,
                                          lora_r=_r, lora_alpha=_a)

    # Preprocess inputs — checkpoint-specific AA remap + spacing
    train_df = _preprocess_sequences(train_df, checkpoint)
    valid_df = _preprocess_sequences(valid_df, checkpoint)
    if test_df is not None:
        test_df = _preprocess_sequences(test_df, checkpoint)


    # Create Datasets. ESM path uses dynamic per-batch padding via
    # DataCollatorWithPadding below, since ESM's classifier head is masked
    # (via _MeanPoolHead / _ClsPoolHead) so training and inference produce
    # the same logits regardless of the padded length that lands in the
    # collated batch.
    # T5 path uses GLOBAL padding: T5EncoderClassificationHead does an
    # unmasked mean over hidden states, so per-batch padding would let the
    # same sequence produce different predictions depending on the batch it
    # sits in (or the padded length inference chose). Global padding matches
    # inference's global-pad behavior, keeping training-eval and production
    # inference logit-identical for the T5 branch until a masked head lands.
    _pad_train = "esm" not in checkpoint  # ESM=False (dynamic), T5=True (global)
    train_set=create_dataset(tokenizer,list(train_df['sequence']),list(train_df['label']), padding=_pad_train)
    valid_set=create_dataset(tokenizer,list(valid_df['sequence']),list(valid_df['label']), padding=_pad_train)
    test_set = create_dataset(tokenizer, list(test_df['sequence']), list(test_df['label']), padding=_pad_train) if test_df is not None else None

    # Start from an empty checkpoint dir. /home/ubuntu survives across jobs on a reused
    # worker (out/ is wiped by the wrapper, this dir is not), and the Trainer's
    # save_total_limit rotation globs output_dir for checkpoint-*, so a previous job's
    # checkpoints would be rotated alongside this run's.
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)

    # Tamarind-Bio/tamarind-finetune-plm: log the training loss about ten times per epoch (the built-in logged once
    # per epoch) so the live loss curve has points to draw. Evaluation, saving and best-model selection stay per epoch.
    _steps_per_epoch = max(1, math.ceil(len(train_set) / max(1, batch * accum)))
    _logging_steps = max(1, _steps_per_epoch // 10)

    # Huggingface Trainer arguments
    args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=_logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        # Best-model selection metric per task. Regression: Spearman (bigger is
        # better). Classification (v2): balanced_accuracy — plain accuracy
        # picked majority-class-collapsed epochs on unbalanced sets (audit d).
        # Tamarind-Bio/tamarind-finetune-plm: select by `score`, which equals spearmanr (regression) or balanced_accuracy
        # (classification) in every case the built-in handled, and stays finite when a regression validation set has a single
        # row (see compute_metrics), so the best epoch HF restores is the one the platform registers.
        metric_for_best_model="score",
        greater_is_better=True,
        learning_rate=lr,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=val_batch,
        gradient_accumulation_steps=accum,
        num_train_epochs=epochs,
        seed=seed,
        deepspeed=None,
        fp16=mixed,
    )

    # Metric definition for validation data.
    #
    # v2 (2026-09-24): emit richer per-task metric sets. Regression adds Pearson
    # / MAE / RMSE (audit b: raw-MSE loss made MAE the actually-useful number).
    # Classification adds balanced_accuracy / MCC / F1-macro (audit d).
    # HF's ``metric_for_best_model`` (set above) selects the checkpoint by one
    # of these keys, so their names are load-bearing — do not rename without
    # updating both sites.
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if num_labels > 1:  # classification
            pred_ids = np.argmax(predictions, axis=1)
            return {
                "accuracy": accuracy_score(labels, pred_ids),
                "balanced_accuracy": balanced_accuracy_score(labels, pred_ids),
                "score": balanced_accuracy_score(labels, pred_ids),  # Tamarind: the objective, == selection metric
                "mcc": matthews_corrcoef(labels, pred_ids),
                "f1_macro": f1_score(labels, pred_ids, average="macro", zero_division=0),
            }
        # Regression. predictions arrive as (N, 1); flatten for scipy/sklearn.
        preds = np.ravel(predictions).astype(np.float64)
        y = np.ravel(labels).astype(np.float64)
        # scipy correlation stats raise on <2 rows (undefined). The <20-row
        # val_only_v1_fallback path can produce a single-row val split when
        # the dataset is very small (2-5 unique sequences), and evaluating
        # the first epoch would abort the entire run before a checkpoint or
        # metrics get registered. Emit NaN and let the rest of the metric
        # dict populate normally; the load_best_model_at_end selection
        # metric is spearmanr, and its NaN is handled by max()'s None fallback
        # in the val_metrics reader that picks the best epoch.
        n = len(preds)
        if n < 2:
            rho, pearson = float("nan"), float("nan")
        else:
            rho = stats.spearmanr(preds, y).correlation
            pearson = stats.pearsonr(preds, y).statistic
        return {
            "spearmanr": rho,
            # Tamarind-Bio/tamarind-finetune-plm: the objective and the selection metric. Spearman, unless it is undefined (a
            # single validation row, constant validation labels, or constant predictions), when it is the negative RMSE, so
            # every evaluation has a finite objective and a best epoch exists.
            "score": selection_score(rho, preds, y),
            "pearsonr": pearson,
            "mae": mean_absolute_error(y, preds),
            "rmse": float(np.sqrt(mean_squared_error(y, preds))),
        }

    # Dynamic padding collator — pads each batch to its own max instead of the
    # dataset-wide max (audit f: 3.1h on 8.6k sequences at batch=1 came from
    # global padding to the dataset's longest single sequence).
    from transformers import DataCollatorWithPadding
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Trainer -- weighted-loss variant when class weights are supplied.
    trainer_cls = _WeightedLossTrainer if (class_weights is not None and num_labels > 1) else Trainer
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=valid_set,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience), *extra_callbacks],
    )
    if class_weights is not None and num_labels > 1:
        trainer_kwargs["class_weights"] = class_weights
    trainer = trainer_cls(**trainer_kwargs)

    # Train model. load_best_model_at_end reloads the best checkpoint INSIDE train(), so
    # once it returns `model` holds the best weights and the checkpoints are dead weight.
    # Removed on failure too: nothing resumes a plm-finetune run from them.
    try:
        trainer.train()
    finally:
        shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)

    # Return trainer too, so the caller can .predict(test_set) for held-out
    # metrics; the loss history is trainer.state.log_history.
    return tokenizer, model, trainer, test_set

def save_model(model,filepath):
# Saves all parameters that were changed during finetuning

    # Create a dictionary to hold the non-frozen parameters
    non_frozen_params = {}

    # Iterate through all the model parameters
    for param_name, param in model.named_parameters():
        # If the parameter has requires_grad=True, add it to the dictionary
        if param.requires_grad:
            non_frozen_params[param_name] = param

    # Save only the finetuned parameters 
    torch.save(non_frozen_params, filepath)

    
def load_model(checkpoint, filepath, num_labels=1, mixed=True, full=False, deepspeed=True,
               dropout=0.0, lora_r=None, lora_alpha=None, method=None, pool=None, lora_bias=None):
    """Rebuild the trained model and load its finetuned weights.

    v2 kwargs (2026-09-24): ``method`` selects a LoRA preset that fills in
    ``lora_r``/``lora_alpha``/``lora_bias``/``pool`` when they're not passed
    explicitly. v1 back-compat (2026-09-25 fix): when ``method`` is None
    (i.e. an old customer model whose row has no ``method`` key), pool_effective
    resolves to None so load_esm_model preserves HF's original classifier head.
    Old customer models were trained via load_esm_model with pool=None (no swap
    branch existed), so swapping the head at reload time would rebuild the
    wrong module structure and misalign the loaded state dict. LoRA r/alpha/bias
    fall back to Schmirler's paper values (4/1/"all") when the caller doesn't
    supply them and method is None, matching what v1 hardcoded.
    """
    if method:
        _r, _a, _bias, _pool = _resolve_method(method, lora_r_override=lora_r)
    else:
        # v1: caller supplies lora_r/alpha explicitly (from the model row's
        # Sequence). pool stays None so load_esm_model preserves the HF head.
        _r, _a, _bias, _pool = 4, 1, "all", None
    lora_r_effective = lora_r if lora_r is not None else _r
    lora_alpha_effective = lora_alpha if lora_alpha is not None else _a
    lora_bias_effective = lora_bias if lora_bias is not None else _bias
    pool_effective = pool if pool is not None else _pool

    # load model
    if "esm" in checkpoint:
        model, tokenizer = load_esm_model(
            checkpoint, num_labels, mixed, full, deepspeed,
            lora_r=lora_r_effective, lora_alpha=lora_alpha_effective,
            lora_bias=lora_bias_effective, pool=pool_effective, dropout=dropout,
        )
    else:
        model, tokenizer = load_T5_model(
            checkpoint, num_labels, mixed, full, deepspeed, dropout,
            lora_r=lora_r_effective, lora_alpha=lora_alpha_effective,
        )

    # Load the non-frozen parameters from the saved file
    # Tamarind-Bio/tamarind-finetune-plm: weights saved by a GPU run hold CUDA tensors, which a CPU-only machine cannot restore.
    # Load onto the CPU; the caller moves the model to whatever device it uses.
    non_frozen_params = torch.load(filepath, weights_only=True, map_location="cpu")

    # Assign the non-frozen parameters to the corresponding parameters of the model
    for param_name, param in model.named_parameters():
        if param_name in non_frozen_params:
            param.data = non_frozen_params[param_name].data

    return tokenizer, model
