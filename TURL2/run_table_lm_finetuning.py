# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for language modeling on a text file (GPT, GPT-2, BERT, RoBERTa).
GPT and GPT-2 are fine-tuned using a causal language modeling (CLM) loss while BERT and RoBERTa are fine-tuned
using a masked language modeling (MLM) loss.
"""

from __future__ import absolute_import, division, print_function
from torch.optim import AdamW


from torch import amp
from contextlib import nullcontext

# new API objects
autocast = amp.autocast
#scaler = amp.GradScaler(device='cuda') if args.fp16 else None




import argparse
import glob
import logging
import os
import pickle
import random
import re
import shutil
import time 
import pynvml


import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler, RandomSampler
from torch.utils.data.distributed import DistributedSampler

try:
    from torch.utils.tensorboard import SummaryWriter
except:
    from tensorboardX import SummaryWriter

from tqdm import tqdm, trange

from data_loader.data_loaders import *
from model.configuration import TableConfig
from model.model import TableMaskedLM
from transformers import BertTokenizer, WEIGHTS_NAME, AdamW, get_linear_schedule_with_warmup
from model.metric import *
from utils.util import *

logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    'table': (TableConfig, TableMaskedLM, BertTokenizer)
}



torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")  
except Exception:
    pass






def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def _rotate_checkpoints(args, checkpoint_prefix, use_mtime=False):
    if not args.save_total_limit:
        return
    if args.save_total_limit <= 0:
        return

    # Check if we should delete older checkpoint(s)
    glob_checkpoints = glob.glob(os.path.join(args.output_dir, '{}-*'.format(checkpoint_prefix)))
    if len(glob_checkpoints) <= args.save_total_limit:
        return

    ordering_and_checkpoint_path = []
    for path in glob_checkpoints:
        if use_mtime:
            ordering_and_checkpoint_path.append((os.path.getmtime(path), path))
        else:
            regex_match = re.match('.*{}-([0-9]+)'.format(checkpoint_prefix), path)
            if regex_match and regex_match.groups():
                ordering_and_checkpoint_path.append((int(regex_match.groups()[0]), path))

    checkpoints_sorted = sorted(ordering_and_checkpoint_path)
    checkpoints_sorted = [checkpoint[1] for checkpoint in checkpoints_sorted]
    number_of_checkpoints_to_delete = max(0, len(checkpoints_sorted) - args.save_total_limit)
    checkpoints_to_be_deleted = checkpoints_sorted[:number_of_checkpoints_to_delete]
    for checkpoint in checkpoints_to_be_deleted:
        logger.info("Deleting older checkpoint [{}] due to args.save_total_limit".format(checkpoint))
        shutil.rmtree(checkpoint)


def train(args, config, train_dataset, model, tokenizer,eval_dataset = None, sample_distribution=None):
    """ Train the model """
    if args.local_rank in [-1, 0]:
        tb_writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))

    pynvml.nvmlInit()
    gpu_count = pynvml.nvmlDeviceGetCount()

    
    args.train_batch_size = args.per_gpu_train_batch_size * max(1, args.n_gpu)
    train_sampler = RandomSampler(train_dataset) if args.local_rank == -1 else DistributedSampler(train_dataset)
    train_dataloader = EntityTableLoader(train_dataset, sampler=train_sampler, batch_size=args.train_batch_size, max_entity_candidate=args.max_entity_candidate, \
                                        mlm_probability=args.mlm_probability, ent_mlm_probability=args.ent_mlm_probability, is_train=True, \
                                        sample_distribution=sample_distribution,use_cand=args.use_cand)

    if args.max_steps > 0:
        t_total = args.max_steps
        args.num_train_epochs = args.max_steps // (len(train_dataloader) // args.gradient_accumulation_steps) + 1
    else:
        t_total = len(train_dataloader) // args.gradient_accumulation_steps * args.num_train_epochs

    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total)
    #scaler = GradScaler()
    #scaler = GradScaler("cuda") if args.fp16 else None
    scaler = amp.GradScaler(device='cuda') if args.fp16 else None




    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint

        optimizer.load_state_dict(torch.load(os.path.join(checkpoint, "optimizer.pt")))
        scheduler.load_state_dict(torch.load(os.path.join(checkpoint, "scheduler.pt")))
        logger.info("Resumed training from %s", checkpoint)


    # multi-gpu training 
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Distributed training 
    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                          output_device=args.local_rank,
                                                          find_unused_parameters=True)

    
    
    def _check_idx(name, tensor, limit):
        if tensor is None:
            raise RuntimeError(f"[ERROR] {name} is None")
        if tensor.numel() == 0:
            raise RuntimeError(f"[ERROR] {name} is empty")

        tmin = tensor.min().item()
        tmax = tensor.max().item()

        if tmin < 0 or tmax >= limit:
            raise RuntimeError(
                f"[ERROR] {name}: min={tmin}, max={tmax}, limit={limit} → INVALID indices"
            )
        else:
            print(f"[OK] {name}: min={tmin}, max={tmax}, limit={limit}")


    
    
    
    
    # Train!
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.per_gpu_train_batch_size)
    logger.info("  Total train batch size (w. parallel, distributed & accumulation) = %d",
                   args.train_batch_size * args.gradient_accumulation_steps * (torch.distributed.get_world_size() if args.local_rank != -1 else 1))
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", t_total)

    global_step = 0
    # --- timing: start ---
    t_train_start = time.time()

    tr_loss, logging_loss = 0.0, 0.0
    tok_tr_loss, tok_logging_loss, ent_tr_loss, ent_logging_loss = 0.0, 0.0, 0.0, 0.0
    # tok_tr_acc, tok_logging_acc, ent_tr_acc, ent_logging_acc = 0.0, 0.0, 0.0, 0.0
    # tok_tr_mr, tok_logging_mr, ent_tr_mr, ent_logging_mr = 0.0, 0.0, 0.0, 0.0
    # model.module.resize_token_embeddings(len(tokenizer))
    model.zero_grad()
    train_iterator = trange(int(args.num_train_epochs), desc="Epoch", disable=args.local_rank not in [-1, 0])
    set_seed(args)  # Added here for reproducibility (even between python 2 and 3)
    num_epoch=0
    for _ in train_iterator:
        num_epoch+=1
        epoch_start_time = time.time()
        epoch_power_samples = []

        epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=args.local_rank not in [-1, 0])
        for step, batch in enumerate(epoch_iterator):
            _,input_tok, input_tok_type, input_tok_pos, input_tok_labels, input_tok_mask, \
                input_ent, input_ent_type, input_ent_pos, input_ent_labels, input_ent_mask, candidate_entity_set, _, exclusive_ent_mask, core_entity_mask = batch
            input_tok = input_tok.to(args.device)
            input_tok_type = input_tok_type.to(args.device)
            input_tok_pos = input_tok_pos.to(args.device)
            input_tok_mask = input_tok_mask.to(args.device)
            input_tok_labels = input_tok_labels.to(args.device)
            input_ent = input_ent.to(args.device)
            input_ent_type = input_ent_type.to(args.device)
            input_ent_pos = input_ent_pos.to(args.device)
            input_ent_mask = input_ent_mask.to(args.device)
            input_ent_labels = input_ent_labels.to(args.device)
            candidate_entity_set = candidate_entity_set.to(args.device)
            core_entity_mask = core_entity_mask.to(args.device)


            if step % args.logging_steps == 0 and args.local_rank in [-1, 0]:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # first GPU 
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # W
                epoch_power_samples.append(power)



            mm = model.module if hasattr(model, "module") else model

            

            # === STEP 1: extra safety checks for TYPE and POSITION indices ===
            mm  = model.module if hasattr(model, "module") else model
            emb = mm.table.embeddings



            (
                table_id,
                input_tok,
                input_tok_type,
                input_tok_pos,
                input_tok_labels,
                input_tok_mask,
                input_ent,
                input_ent_type,
                input_ent_pos,
                input_ent_labels,
                input_ent_mask,
                candidate_entity_set,
                core_entity_label,
                exclusive_ent_mask,
                core_entity_mask
            ) = batch



            device = args.device
            pin_nb = getattr(train_dataloader, "pin_memory", False)

            def _move(x, dtype=None):
                if torch.is_tensor(x):
                    return x.to(device=device, dtype=dtype, non_blocking=pin_nb)
                return x  # keep None or non-tensor as-is

            # required tensors 
            input_tok         = _move(input_tok,         torch.long)
            input_tok_type    = _move(input_tok_type,    torch.long)
            input_tok_labels  = _move(input_tok_labels,  torch.long)
            input_tok_mask    = _move(input_tok_mask,    torch.long)

            input_ent         = _move(input_ent,         torch.long)
            input_ent_type    = _move(input_ent_type,    torch.long)
            input_ent_pos     = _move(input_ent_pos,     torch.long)
            input_ent_labels  = _move(input_ent_labels,  torch.long)
            input_ent_mask    = _move(input_ent_mask,    torch.long)

            candidate_entity_set = _move(candidate_entity_set, torch.long)

            # optional tensors 
            core_entity_label  = _move(core_entity_label,  torch.long) if core_entity_label  is not None else None
            exclusive_ent_mask = _move(exclusive_ent_mask, torch.long) if exclusive_ent_mask is not None else None
            core_entity_mask   = _move(core_entity_mask)                if core_entity_mask   is not None else None

       
            if args.exclusive_ent == 2 and core_entity_mask is None:
                # boolean mask of shape [B, T_ent]; "no core entities" by default
                core_entity_mask = torch.zeros_like(input_ent_mask, dtype=torch.bool, device=device)

  
            B = int(input_tok.size(0))
            if core_entity_label is None:
                core_entity_label = torch.full((B,), -1, dtype=torch.long, device=device)


            T_tok = int(input_tok.size(1))
            input_tok_pos = torch.arange(T_tok, device=device, dtype=torch.long).unsqueeze(0).expand(B, T_tok)




            input_tok_pos = torch.arange(T_tok, device=device).unsqueeze(0).expand(B, T_tok)
          




            # ==== HARD RANGE CHECKS (robust) ====
            m = model.module if hasattr(model, "module") else model

            # token + type vocab sizes
            tok_V  = int(getattr(m.config, "vocab_size"))
            type_V = int(getattr(m.config, "type_vocab_size", 2))

            # 1) Try to find the entity embedding module by name
            ent_V = None
            ent_embed_name = None
            for name, mod in m.named_modules():
                if isinstance(mod, torch.nn.Embedding) and "entity" in name and hasattr(mod, "num_embeddings"):
                    ent_V = int(mod.num_embeddings)
                    ent_embed_name = name
                    break

            # Fallback to config
            if not ent_V or ent_V <= 0:
                cfg_ent_V = int(getattr(m.config, "entity_vocab_size", 0))
                if cfg_ent_V > 0:
                    ent_V = cfg_ent_V
                    ent_embed_name = "config.entity_vocab_size"

            # Data-derived fallback (safe): max id seen + 1
            if not ent_V or ent_V <= 0:
                max_in_batch = 0
                if input_ent.numel() > 0:
                    max_in_batch = max(max_in_batch, int(input_ent.max().item()))
                if candidate_entity_set.numel() > 0:
                    max_in_batch = max(max_in_batch, int(candidate_entity_set.max().item()))
                ent_V = max_in_batch + 1
                ent_embed_name = "batch-derived(max_id+1)"




            model.train()

            # ---------- AMP FORWARD + LOSS for faster training ----------
            from contextlib import nullcontext
            from torch.nn import CrossEntropyLoss

            amp_ctx = autocast('cuda', dtype=torch.float16) if getattr(args, "fp16", False) else nullcontext()

            def _pick_logits(outputs, name):
                # find a 3D tensor [B, T, C] among tuple/list/dict outputs
                if isinstance(outputs, (tuple, list)):
                    for t in outputs:
                        if torch.is_tensor(t) and t.dim() == 3:
                            return t
                if isinstance(outputs, dict):
                    for k in ("logits", "prediction_scores"):
                        t = outputs.get(k, None)
                        if torch.is_tensor(t) and t.dim() == 3:
                            return t
                raise RuntimeError(f"Could not find [B,T,C] logits in {name} outputs.")

            with amp_ctx:
                # forward
                tok_outputs, ent_outputs = model(
                    input_tok,
                    input_tok_type,
                    input_tok_pos,
                    input_tok_mask,
                    input_ent,
                    input_ent_type,
                    input_ent_mask,
                    candidate_entity_set,
                    input_tok_labels,
                    input_ent_labels,
                    exclusive_ent_mask
                )

                # -------------ROBUST TOKEN LOGITS and LOSS extraction -------------
                # ------------------------------------------------------------------
                tok_prediction_scores = _pick_logits(tok_outputs, "token")   # [B, T_tok_model, Vtok]
                Vtok = tok_prediction_scores.size(-1)

                # If model already returned a scalar loss in outputs[0], use it; otherwise compute it.
                if isinstance(tok_outputs, (tuple, list)) and torch.is_tensor(tok_outputs[0]) and tok_outputs[0].dim() == 0:
                    tok_loss = tok_outputs[0]
                else:
                    # compute token loss alone
                    assert input_tok_labels is not None, "token labels missing when computing tok loss"
                    B_tok, T_tok_model, _ = tok_prediction_scores.size()
                    labels_tok = input_tok_labels
                    assert labels_tok.size(0) == B_tok, "token labels batch mismatch"

                    T_tok_labels = labels_tok.size(1)
                    if T_tok_labels > T_tok_model:
                        labels_tok = labels_tok[:, :T_tok_model]
                    elif T_tok_labels < T_tok_model:
                        pad = labels_tok.new_full((B_tok, T_tok_model - T_tok_labels), -100)
                        labels_tok = torch.cat([labels_tok, pad], dim=1)

                    logits_tok_flat = tok_prediction_scores.contiguous().view(-1, Vtok)
                    labels_tok_flat = labels_tok.contiguous().view(-1).to(dtype=torch.long, device=logits_tok_flat.device)

                    valid_tok = (labels_tok_flat >= 0) & (labels_tok_flat < Vtok)
                    labels_tok_flat = torch.where(valid_tok, labels_tok_flat, torch.full_like(labels_tok_flat, -100))

                    tok_loss = CrossEntropyLoss(ignore_index=-100, reduction="mean")(logits_tok_flat, labels_tok_flat)

                    

                # -------------ROBUST Entity LOGITS and LOSS extraction -------------
                # ------------------------------------------------------------------
                ent_prediction_scores = _pick_logits(ent_outputs, "entity")  # [B, T_ent_model, C]
                B_ent, T_ent_model, C = ent_prediction_scores.size()

                if exclusive_ent_mask is not None and \
                exclusive_ent_mask.shape == ent_prediction_scores.shape:
                    ent_prediction_scores = ent_prediction_scores.masked_fill(exclusive_ent_mask.bool(), float("-1e9"))

                assert input_ent_labels is not None, "entity labels missing when computing ent loss"
                labels_ent = input_ent_labels
                assert labels_ent.size(0) == B_ent, "entity labels batch mismatch"


                T_ent_labels = labels_ent.size(1)
                if T_ent_labels > T_ent_model:
                    labels_ent = labels_ent[:, :T_ent_model]
                elif T_ent_labels < T_ent_model:
                    pad = labels_ent.new_full((B_ent, T_ent_model - T_ent_labels), -100)
                    labels_ent = torch.cat([labels_ent, pad], dim=1)

                logits_ent_flat = ent_prediction_scores.contiguous().view(-1, C)
                labels_ent_flat = labels_ent.contiguous().view(-1).to(dtype=torch.long, device=logits_ent_flat.device)

                valid_ent = (labels_ent_flat >= 0) & (labels_ent_flat < C)
                labels_ent_flat = torch.where(valid_ent, labels_ent_flat, torch.full_like(labels_ent_flat, -100))

                ent_loss = CrossEntropyLoss(ignore_index=-100, reduction="mean")(logits_ent_flat, labels_ent_flat)

                
                
                
                # ---------- total loss ----------
                loss = tok_loss + ent_loss





            # ---------- average loss across GPUs (DP) ----------
            if args.n_gpu > 1:
                loss = loss.mean()
                tok_loss = tok_loss.mean()
                ent_loss = ent_loss.mean()


            loss_for_backward = loss
            if args.gradient_accumulation_steps > 1:
                loss_for_backward = loss_for_backward / args.gradient_accumulation_steps


            use_fp16 = bool(getattr(args, "fp16", False))
            if use_fp16:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()


            tr_loss     += float(loss.detach().item())
            tok_tr_loss += float(tok_loss.detach().item())
            ent_tr_loss += float(ent_loss.detach().item())


            if (step + 1) % args.gradient_accumulation_steps == 0:
                # gradient clipping
                max_gn = getattr(args, "max_grad_norm", 0.0) or 0.0
                if max_gn > 0:
                    if use_fp16:
                        # unscale before clipping
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_gn)

                # optimizer step (AMP or FP32)
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                # scheduler 
                if scheduler is not None:
                    scheduler.step()

                # zero grads
                optimizer.zero_grad(set_to_none=True)

                # global step
                global_step += 1

                # ---------- logging ----------
                if args.local_rank in [-1, 0] and args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    if args.local_rank == -1 and args.evaluate_during_training:
                        results = evaluate(args, config, eval_dataset, model, sample_distribution=sample_distribution)
                        for key, value in results.items():
                            tb_writer.add_scalar(f'eval_{key}', value, global_step)

                    try:
                        cur_lr = scheduler.get_last_lr()[0]
                    except Exception:
                        cur_lr = scheduler.get_lr()[0]

                    tb_writer.add_scalar('lr', cur_lr, global_step)
                    tb_writer.add_scalar('loss', (tr_loss - logging_loss) / args.logging_steps, global_step)
                    logging_loss = tr_loss
                    tb_writer.add_scalar('tok_loss', (tok_tr_loss - tok_logging_loss) / args.logging_steps, global_step)
                    tok_logging_loss = tok_tr_loss
                    tb_writer.add_scalar('ent_loss', (ent_tr_loss - ent_logging_loss) / args.logging_steps, global_step)
                    ent_logging_loss = ent_tr_loss

                # ---------- checkpointing ----------
                if args.local_rank in [-1, 0] and args.save_steps > 0 and global_step % args.save_steps == 0:
                    checkpoint_prefix = "checkpoint"
                    output_dir = os.path.join(args.output_dir, f"{checkpoint_prefix}-{global_step}")
                    os.makedirs(output_dir, exist_ok=True)

                    #  Save model 
                    model_to_save = model.module if hasattr(model, "module") else model
                    model_to_save.save_pretrained(output_dir)

                    #  Save tokenizer as well for vocab alignment !!!!!
                    if 'tokenizer' in globals() and tokenizer is not None:
                        tokenizer.save_pretrained(output_dir)

                    #  Save training args, optimizer, scheduler
                    torch.save(args, os.path.join(output_dir, "training_args.bin"))
                    torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                    torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))

                    logger.info("Saving model + tokenizer checkpoint to %s", output_dir)

                    #  Rotate checkpoints if limit is set and exceeded
                    _rotate_checkpoints(args, checkpoint_prefix)


            if args.max_steps > 0 and global_step > args.max_steps:
                epoch_iterator.close()
                break
        

        
        # ---------- Evaluation at end of epoch ----------
        if args.do_eval and args.local_rank in [-1, 0]:
            checkpoint = os.path.join(args.output_dir, f"checkpoint-{global_step*100}")
            if os.path.exists(checkpoint):
                # unwrap if DataParallel
                base_model = model.module if hasattr(model, "module") else model
                from model.model import TableMaskedLM
                live_is_simple = False
                try:
                    live_is_simple = bool(getattr(base_model.table, "is_simple", False))
                except Exception:
                    pass
                eval_model = TableMaskedLM.from_pretrained(checkpoint, is_simple=live_is_simple)
                eval_model.to(args.device)
            else:
                # Fallback: just use the current model 
                eval_model = model.module if hasattr(model, "module") else model
                eval_model = eval_model.to(args.device)

            eval_model.eval()  # disable dropout, batchnorm

            with torch.no_grad():
                metrics = evaluate(
                    args, config, eval_dataset, eval_model,
                    prefix=f"epoch-{num_epoch}",
                    sample_distribution=sample_distribution
                )

            # Save results to file
            output_eval_file = os.path.join(args.output_dir, "eval_results_epoch.txt")
            with open(output_eval_file, "a") as writer:
                writer.write(f"Epoch {num_epoch} - Step {global_step}\n")
                for key in [
                    "core_ent_eval_map",
                    "ent_eval_acc",
                    "ent_eval_loss",
                    "ent_eval_mr",
                    "tok_eval_acc",
                    "tok_eval_loss",
                    # Core entity F1 metrics 
                    "core_ent_precision",
                    "core_ent_recall",
                    "core_ent_f1",
                ]:
                    if key in metrics:
                        writer.write(f"{key} = {metrics[key]}\n")
                writer.write("\n")




        # ---------- Paramaters for comparing different results with different training data ----------
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        avg_step_time = epoch_duration / len(epoch_iterator)
        effective_batch = args.per_gpu_train_batch_size * max(1, torch.cuda.device_count()) * args.gradient_accumulation_steps
        throughput = effective_batch / avg_step_time




        if args.local_rank in [-1, 0]:
            gpu_stats = []
            total_power = 0
            total_mem = 0
            util_sum = 0

            for i in range(gpu_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu   # % utilization
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024**3)  # GB
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0   # W

                gpu_stats.append((i, util, mem, power))
                util_sum += util
                total_mem += mem
                total_power += power

            avg_util = util_sum / gpu_count
            avg_mem = total_mem / gpu_count
            avg_nvml_power = total_power / gpu_count



        efficiency_file = os.path.join(args.output_dir, "efficiency.txt")
        avg_sampled_power = sum(epoch_power_samples) / len(epoch_power_samples) if epoch_power_samples else 0
        energy_kWh = (avg_sampled_power * epoch_duration) / 3600000  # Convert J to kWh (1 kWh = 3,600,000 J)
        with open(efficiency_file, "a") as ef:
            ef.write(f"  Estimated energy (kWh): {energy_kWh:.4f}\n\n")

        with open(efficiency_file, "a") as ef:
            ef.write(f"Epoch {num_epoch} - Step {global_step}\n")
            ef.write(f"  Avg GPU util (%): {avg_util:.2f}\n")
            ef.write(f"  Avg GPU memory (GB): {avg_mem:.2f}\n")
            ef.write(f"  Avg GPU power (W): {avg_nvml_power:.2f}\n")
            for (i, util, mem, power) in gpu_stats:
                ef.write(f"    GPU {i}: util={util}%, mem={mem:.2f}GB, power={power:.2f}W\n")
            ef.write("\n")


        if args.local_rank in [-1, 0]:
            time_file = os.path.join(args.output_dir, "train_time.txt")
            with open(time_file, "a") as f:
                f.write(f"Epoch {num_epoch}:\n")
                f.write(f"  Duration (s): {epoch_duration:.2f}\n")
                f.write(f"  Duration (min): {epoch_duration/60:.2f}\n")
                f.write(f"  Avg step time (s): {avg_step_time:.4f}\n")
                f.write(f"  Throughput (examples/sec): {throughput:.2f}\n\n")
            
        if args.max_steps > 0 and global_step > args.max_steps:
            train_iterator.close()
            break

    # --- timing: end ---
    elapsed_sec = time.time() - t_train_start
    elapsed_min = elapsed_sec / 60.0


    logger.info(f"[TIME] Total training time: {elapsed_sec:.1f}s ({elapsed_min:.2f} min)")


    try:
        out_dir = getattr(args, "output_dir", ".")
        with open(os.path.join(out_dir, "train_time.txt"), "a") as f:
            f.write(f"total_seconds={elapsed_sec:.3f}\n")
            f.write(f"total_minutes={elapsed_min:.3f}\n")
    except Exception as e:
        logger.warning(f"Could not write train_time.txt: {e}")


    try:
        tb_writer.add_scalar("time/total_minutes", elapsed_min, global_step)
    except Exception:
        pass

    
    # ---------- Final checkpoint at end of training to do the eval with it ----------
    if args.local_rank in [-1, 0]:
        # Save final checkpoint
        output_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        os.makedirs(output_dir, exist_ok=True)
        
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(output_dir)
        
        # Save tokenizer if available
        if 'tokenizer' in globals() and tokenizer is not None:
            tokenizer.save_pretrained(output_dir)
        
        # Save training args, optimizer, scheduler
        torch.save(args, os.path.join(output_dir, "training_args.bin"))
        torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
        torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
        
        logger.info("Saving final checkpoint to %s", output_dir)
        
        tb_writer.close()

    return global_step, tr_loss / global_step


def evaluate(args, config, eval_dataset, model, prefix="",sample_distribution=None):
    # Loop to handle MNLI double evaluation (matched, mis-matched)
    eval_output_dir = args.output_dir

    if not os.path.exists(eval_output_dir) and args.local_rank in [-1, 0]:
        os.makedirs(eval_output_dir)

    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    # Note that DistributedSampler samples randomly
    eval_sampler = SequentialSampler(eval_dataset) if args.local_rank == -1 else DistributedSampler(eval_dataset)
    eval_dataloader = EntityTableLoader(eval_dataset, sampler=eval_sampler, batch_size=args.eval_batch_size, max_entity_candidate=args.max_entity_candidate, \
                                        mlm_probability=args.mlm_probability, ent_mlm_probability=args.ent_mlm_probability, is_train=False, \
                                        sample_distribution=sample_distribution, use_cand=args.use_cand)

    # multi-gpu evaluate
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Eval!
    logger.info("***** Running evaluation {} *****".format(prefix))
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    tok_eval_loss = 0.0
    ent_eval_loss = 0.0
    tok_eval_acc = 0.0
    ent_eval_acc = 0.0
    ent_eval_mr = 0.0
    core_ent_eval_map = 0.0
    
    # ---------------- TP/FP/FN counting for Core Entity F1 metrics ----------------

    core_ent_tp = 0.0
    core_ent_fp = 0.0
    core_ent_fn = 0.0
    
    nb_eval_steps = 0
    model.eval()

    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        (
            _,
            input_tok, input_tok_type, input_tok_pos, input_tok_labels, input_tok_mask,
            input_ent, input_ent_type, input_ent_pos, input_ent_labels, input_ent_mask,
            candidate_entity_set, core_entity_set, _, _
        ) = batch


        input_tok         = input_tok.to(args.device)
        input_tok_type    = input_tok_type.to(args.device)
        input_tok_pos     = input_tok_pos.to(args.device)
        input_tok_mask    = input_tok_mask.to(args.device)
        input_tok_labels  = input_tok_labels.to(args.device)

        input_ent         = input_ent.to(args.device)
        input_ent_type    = input_ent_type.to(args.device)
        input_ent_mask    = input_ent_mask.to(args.device)
        input_ent_labels  = input_ent_labels.to(args.device)          # [B, T_lab]
        candidate_entity_set = candidate_entity_set.to(args.device)
        core_entity_set      = core_entity_set.to(args.device)

        with torch.no_grad():

            tok_outputs, ent_outputs = model(
                input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent, input_ent_type, input_ent_mask, candidate_entity_set,
                input_tok_labels, input_ent_labels, None
            )

            # ---- losses from model ----
            tok_loss = tok_outputs[0]
            ent_loss = ent_outputs[0]

            # ---- scores ----
            tok_prediction_scores = tok_outputs[1]   # [B, T_tok, Vtok] 

            ent_prediction_scores = None
            if isinstance(ent_outputs, (list, tuple)) and len(ent_outputs) > 1:

                maybe_logits = ent_outputs[1]
                if torch.is_tensor(maybe_logits) and maybe_logits.dim() >= 2:
                    ent_prediction_scores = maybe_logits
                else:
                    for _t in ent_outputs:
                        if torch.is_tensor(_t) and _t.dim() >= 2:
                            ent_prediction_scores = _t
                            break

            # ---------------- token metrics ----------------
            tok_acc = accuracy(
                tok_prediction_scores.view(-1, config.vocab_size),
                input_tok_labels.view(-1),
                ignore_index=-1
            )
            

            # ---------------- entity metrics  ----------------
            B = input_ent_mask.size(0)
            T_ent_from_mask = input_ent_mask.size(1)


            ent_acc_val = 0.0
            ent_mr_val  = 0.0
            core_ent_map_val = 0.0

            logits_flat = None
            C = int(getattr(config, "max_entity_candidate", 0))
            T_target = T_ent_from_mask

            if ent_prediction_scores is None:
                # No usable logits this batch
                if not hasattr(evaluate, "_warned_no_ent_logits"):
                    print("[EVAL WARN] No entity logits tensor found in ent_outputs; skipping entity metrics for this batch.")
                    setattr(evaluate, "_warned_no_ent_logits", True)
            else:
                dims = ent_prediction_scores.dim()
                if dims == 3:
                    # [B, T_ent, C]
                    B_logits, T_ent_logits, C = ent_prediction_scores.shape
                    T_target = T_ent_logits
                    logits_flat = ent_prediction_scores.contiguous().view(-1, C)  # [B*T_target, C]
                elif dims == 2:
                    # [B*T_ent, C] 
                    C = ent_prediction_scores.size(-1)
                    T_target = T_ent_from_mask
                    logits_flat = ent_prediction_scores
                else:
                    if not hasattr(evaluate, "_warned_bad_shape"):
                        print("[EVAL WARN] ent_prediction_scores has unexpected shape:", tuple(ent_prediction_scores.shape))
                        setattr(evaluate, "_warned_bad_shape", True)


            T_lab = input_ent_labels.size(1)
            if T_lab < T_target:
                pad_cols = T_target - T_lab
                pad = torch.full((B, pad_cols), -100, dtype=input_ent_labels.dtype, device=input_ent_labels.device)
                labels_ent_padded = torch.cat([input_ent_labels, pad], dim=1)  # [B, T_target]
            elif T_lab > T_target:
                labels_ent_padded = input_ent_labels[:, :T_target]
            else:
                labels_ent_padded = input_ent_labels

            labels_flat = labels_ent_padded.reshape(-1)  # [B*T_target]


            if (logits_flat is not None) and (logits_flat.size(0) == labels_flat.size(0)):
                ent_acc_val = accuracy(
                    logits_flat,                   # [N, C]
                    labels_flat,                   # [N]
                    ignore_index=-100
                ).item()
                ent_mr_val = mean_rank(
                    logits_flat,                   # [N, C]
                    labels_flat                    # [N]
                ).item()
                


                if ent_prediction_scores is not None and ent_prediction_scores.dim() == 3 and ent_prediction_scores.size(1) > 1:
                    core_ent_map_val = mean_average_precision(ent_prediction_scores[:, 1, :], core_entity_set).item()
                    
                    # ---------------- core entity TP/FP/FN counting ----------------


                    

                    core_ent_logits = ent_prediction_scores[:, 1, :]  # [B, C]
                    core_ent_preds = torch.argmax(core_ent_logits, dim=-1)  # [B]
                    

                    core_ent_labels = core_entity_set  # [B, C] - binary mask
                    

                    for b in range(B):
                        pred_ent = core_ent_preds[b].item()
                        is_core = core_ent_labels[b, pred_ent].item() > 0
                        
                        if is_core:
                            core_ent_tp += 1.0
                        else:
                            core_ent_fp += 1.0
             
                    total_core_entities = core_ent_labels.sum().item()
                    core_ent_fn = total_core_entities - core_ent_tp
            else:
                if logits_flat is not None and not hasattr(evaluate, "_warned_mismatch"):
                    print(f"[EVAL WARN] Logits/labels row mismatch: logits {logits_flat.size(0)} vs labels {labels_flat.size(0)}; skipping entity metrics this batch.")
                    setattr(evaluate, "_warned_mismatch", True)

            # ---------------- aggregate per-batch ----------------
            loss = tok_loss + ent_loss
            eval_loss      += loss.mean().item()
            tok_eval_loss  += tok_loss.mean().item()
            ent_eval_loss  += ent_loss.mean().item()
            tok_eval_acc   += tok_acc.item()
            ent_eval_acc   += ent_acc_val
            ent_eval_mr    += ent_mr_val
            core_ent_eval_map += core_ent_map_val

        nb_eval_steps += 1
    

    result = {
        "tok_eval_loss": tok_eval_loss / nb_eval_steps,
        "tok_eval_acc":  tok_eval_acc  / nb_eval_steps,
        "ent_eval_loss": ent_eval_loss / nb_eval_steps,
        "ent_eval_acc":  ent_eval_acc  / nb_eval_steps,
        "ent_eval_mr":   ent_eval_mr   / nb_eval_steps,
        "core_ent_eval_map": core_ent_eval_map / nb_eval_steps,
    }
    
    # ---------------- Calculate Core Entity Precision, Recall, and F1 ----------------
    # Core entity metrics 
    if core_ent_tp + core_ent_fp > 0:
        core_ent_precision = core_ent_tp / (core_ent_tp + core_ent_fp)
    else:
        core_ent_precision = 0.0
        
    if core_ent_tp + core_ent_fn > 0:
        core_ent_recall = core_ent_tp / (core_ent_tp + core_ent_fn)
    else:
        core_ent_recall = 0.0
        
    if core_ent_precision + core_ent_recall > 0:
        core_ent_f1 = 2 * (core_ent_precision * core_ent_recall) / (core_ent_precision + core_ent_recall)
    else:
        core_ent_f1 = 0.0
    

    result.update({

        "core_ent_precision": core_ent_precision,
        "core_ent_recall": core_ent_recall,
        "core_ent_f1": core_ent_f1,
        

        "core_ent_tp": core_ent_tp,
        "core_ent_fp": core_ent_fp,
        "core_ent_fn": core_ent_fn,
    })


    #return {"tok_eval_loss": tok_eval_loss/nb_eval_steps, "tok_eval_acc": tok_eval_acc/nb_eval_steps, "ent_eval_loss": ent_eval_loss/nb_eval_steps, "ent_eval_acc": ent_eval_acc/nb_eval_steps, "ent_eval_mr": ent_eval_mr/nb_eval_steps, "core_ent_eval_map": core_ent_eval_map/nb_eval_steps}
    return result 

def evaluate_analysis(args, config, eval_dataset, model, output_file, prefix="",sample_distribution=None):
    # Loop to handle MNLI double evaluation (matched, mis-matched)
    eval_output_dir = args.output_dir

    if not os.path.exists(eval_output_dir) and args.local_rank in [-1, 0]:
        os.makedirs(eval_output_dir)

    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    # Note that DistributedSampler samples randomly
    eval_sampler = SequentialSampler(eval_dataset) if args.local_rank == -1 else DistributedSampler(eval_dataset)
    eval_dataloader = EntityTableLoader(eval_dataset, sampler=eval_sampler, batch_size=args.eval_batch_size, max_entity_candidate=args.max_entity_candidate, \
                                        mlm_probability=args.mlm_probability, ent_mlm_probability=args.ent_mlm_probability, is_train=False, \
                                        sample_distribution=sample_distribution, use_cand=args.use_cand)

    # multi-gpu evaluate
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Eval!
    logger.info("***** Running evaluation {} *****".format(prefix))
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    tok_eval_loss = 0.0
    ent_eval_loss = 0.0
    tok_eval_acc = 0.0
    ent_eval_acc = 0.0
    ent_eval_acc_5 = 0.0
    ent_eval_acc_10 = 0.0
    ent_eval_mr = 0.0
    core_ent_eval_map = 0.0
    nb_eval_steps = 0
    model.eval()

    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        _,input_tok, input_tok_type, input_tok_pos, input_tok_labels, input_tok_mask, \
            input_ent, input_ent_type, input_ent_pos, input_ent_labels, input_ent_mask, candidate_entity_set, core_entity_set, _, _ = batch
        input_tok = input_tok.to(args.device)
        input_tok_type = input_tok_type.to(args.device)
        input_tok_pos = input_tok_pos.to(args.device)
        input_tok_mask = input_tok_mask.to(args.device)
        input_tok_labels = input_tok_labels.to(args.device)
        input_ent = input_ent.to(args.device)
        input_ent_type = input_ent_type.to(args.device)
        input_ent_pos = input_ent_pos.to(args.device)
        input_ent_mask = input_ent_mask.to(args.device)
        input_ent_labels = input_ent_labels.to(args.device)
        candidate_entity_set = candidate_entity_set.to(args.device)
        core_entity_set = core_entity_set.to(args.device)
        with torch.no_grad():
            tok_outputs, ent_outputs = model(input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                            input_ent, input_ent_type, input_ent_pos, input_ent_mask, candidate_entity_set,
                            input_tok_labels, input_ent_labels)
            tok_prediction_scores = tok_outputs[1]
            ent_prediction_scores = ent_outputs[1]
            core_ent_map = mean_average_precision(ent_prediction_scores[:,1,:], core_entity_set)
            core_ent_eval_map += core_ent_map.item()
            ent_acc = accuracy(ent_prediction_scores.view(-1, config.max_entity_candidate), input_ent_labels.view(-1),ignore_index=-1)
            ent_acc_5 = top_k_acc(ent_prediction_scores.view(-1, config.max_entity_candidate), input_ent_labels.view(-1),ignore_index=-1,k=5)
            ent_acc_10 = top_k_acc(ent_prediction_scores.view(-1, config.max_entity_candidate), input_ent_labels.view(-1),ignore_index=-1,k=10)
            ent_eval_acc += ent_acc.item()
            ent_eval_acc_5 += ent_acc_5.item()
            ent_eval_acc_10 += ent_acc_10.item()
            ent_sorted_predictions = torch.argsort(ent_prediction_scores, dim=-1, descending=True)
            for i in range(input_tok.shape[0]):
                tmp_str = []
                meta = ''
                headers = []
                for j in range(input_tok.shape[1]):
                    if input_tok[i, j] == 0:
                        break
                    if input_tok_pos[i, j] == 0:
                        if len(tmp_str) != 0:
                            if input_tok_type[i, j-1] == 0:
                                meta = eval_dataset.tokenizer.decode(tmp_str)
                            elif input_tok_type[i, j-1] == 1:
                                headers.append(eval_dataset.tokenizer.decode(tmp_str))
                        tmp_str = []
                    if input_tok_labels[i, j] == -1:
                        tmp_str.append(input_tok[i, j].item())
                    else:
                        tmp_str.append(input_tok_labels[i, j].item())
                if len(tmp_str) != 0:
                    if input_tok_type[i, j-1] == 0:
                        meta = eval_dataset.tokenizer.decode(tmp_str)
                    elif input_tok_type[i, j-1] == 1:
                        headers.append(eval_dataset.tokenizer.decode(tmp_str))
                output_file.write(meta+'\n')
                output_file.write('\t'.join(headers)+'\n')
                # pdb.set_trace()
                for j in range(input_ent.shape[1]):
                    if j == 0:
                        pgEnt = eval_dataset.entity_vocab[input_ent[i,j].item()]
                        output_file.write('pgEnt:\t%s\t%d'%(pgEnt['wiki_title'], pgEnt['count'])+'\n')
                    elif j ==1:
                        core_entities = [candidate_entity_set[i,m] for m in range(args.max_entity_candidate) if core_entity_set[i,m]]
                        core_entities = [eval_dataset.entity_vocab[z.item()] for z in core_entities]
                        output_file.write('core entities:\n')
                        output_file.write('\t'.join(['%s:%d'%(z['wiki_title'],z['count']) for z in core_entities])+'\n')
                        output_file.write('core entity predictions (top100):\n')
                        pred_core_entities = ent_sorted_predictions[i,1,:100].tolist()
                        for z in pred_core_entities:
                            if core_entity_set[i,z]:
                                output_file.write('[%s:%f:%d]\t'%(eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['wiki_title'],ent_prediction_scores[i,1,z].item(),eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['count']))
                            else:
                                output_file.write('%s:%f:%d\t'%(eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['wiki_title'],ent_prediction_scores[i,1,z].item(),eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['count']))
                        output_file.write('\n')
                    else:
                        ent = input_ent[i,j]
                        if ent == 0:
                            break
                        ent_label = input_ent_labels[i,j]
                        ent_type = input_ent_type[i,j]
                        pred_entities = ent_sorted_predictions[i,j,:100].tolist()
                        if ent_label == -1:
                            output_file.write('%s\t-1\t%d\n'%(eval_dataset.entity_vocab[ent.item()]['wiki_title'], ent_type))
                        else:
                            output_file.write('%s\t%s:%d\t%d\t'%(eval_dataset.entity_vocab[ent.item()]['wiki_title'], eval_dataset.entity_vocab[candidate_entity_set[i,ent_label].item()]['wiki_title'],eval_dataset.entity_vocab[candidate_entity_set[i,ent_label].item()]['count'], ent_type))
                            for z in pred_entities:
                                if z==ent_label:
                                    output_file.write('[%s:%f:%d]'%(eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['wiki_title'], ent_prediction_scores[i,j,z], eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['count']))
                                    break
                                else:
                                    output_file.write('%s:%f:%d\t'%(eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['wiki_title'], ent_prediction_scores[i,j,z], eval_dataset.entity_vocab[candidate_entity_set[i,z].item()]['count']))
                            output_file.write('\n')
                output_file.write('-'*100+'\n')
        nb_eval_steps += 1
    core_ent_eval_map = core_ent_eval_map/nb_eval_steps
    ent_eval_acc = ent_eval_acc/nb_eval_steps
    ent_eval_acc_5 = ent_eval_acc_5/nb_eval_steps
    ent_eval_acc_10 = ent_eval_acc_10/nb_eval_steps
    logger.info("core_ent_eval_map = %f"%core_ent_eval_map)
    logger.info("ent_eval_acc = %f"%ent_eval_acc)
    logger.info("ent_eval_acc_5 = %f"%ent_eval_acc_5)
    logger.info("ent_eval_acc_10 = %f"%ent_eval_acc_10)


def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--data_dir", default=None, type=str, required=True,
                        help="The input data directory.")
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    parser.add_argument("--model_type", default="bert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--model_name_or_path", default="bert-base-cased", type=str,
                        help="The model checkpoint for weights initialization.")

    parser.add_argument("--mlm", action='store_true',
                        help="Train with masked-language modeling loss instead of language modeling.")
    parser.add_argument("--mlm_probability", type=float, default=0.15,
                        help="Ratio of tokens to mask for masked language modeling loss")
    parser.add_argument("--ent_mlm_probability", type=float, default=0.15,
                        help="Ratio of entities to mask for masked language modeling loss")
    parser.add_argument("--max_entity_candidate", type=int, default=1000,
                        help="num of entity candidate used in training")
    parser.add_argument("--sample_distribution", action='store_true',
                        help="generate candidate from distribution.")
    parser.add_argument("--use_cand", action='store_true',
                        help="Train with collected candidates.")
    parser.add_argument("--exclusive_ent", type=int, default=0,
                        help="whether to mask ent in the same column")


    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Optional directory to store the pre-trained models downloaded from s3 (instread of the default one)")
    parser.add_argument("--block_size", default=-1, type=int,
                        help="Optional input sequence length after tokenization."
                             "The training dataset will be truncated in block of this size for training."
                             "Default to the model max input length for single sentence inputs (take into account special tokens).")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_analysis", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--evaluate_during_training", action='store_true',
                        help="Run evaluation during training at each logging step.")
    parser.add_argument("--do_lower_case", action='store_true',
                        help="Set this flag if you are using an uncased model.")

    parser.add_argument("--per_gpu_train_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--per_gpu_eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=1.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--warmup_steps", default=0, type=int,
                        help="Linear warmup over warmup_steps.")

    parser.add_argument('--logging_steps', type=int, default=50,
                        help="Log every X updates steps.")
    parser.add_argument('--save_steps', type=int, default=50,
                        help="Save checkpoint every X updates steps.")
    parser.add_argument('--save_total_limit', type=int, default=None,
                        help='Limit the total amount of checkpoints, delete the older checkpoints in the output_dir, does not delete by default')
    parser.add_argument("--eval_all_checkpoints", action='store_true',
                        help="Evaluate all checkpoints starting with the same prefix as model_name_or_path ending and ending with step number")
    parser.add_argument("--no_cuda", action='store_true',
                        help="Avoid using CUDA when available")
    parser.add_argument('--overwrite_output_dir', action='store_true',
                        help="Overwrite the content of the output directory")
    parser.add_argument('--overwrite_cache', action='store_true',
                        help="Overwrite the cached training and evaluation sets")
    parser.add_argument('--seed', type=int, default=1,
                        help="random seed for initialization")

    parser.add_argument('--fp16', action='store_true',
                        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit")
    parser.add_argument('--fp16_opt_level', type=str, default='O1',
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
                             "See details at https://nvidia.github.io/apex/amp.html")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="For distributed training: local_rank")
    parser.add_argument('--server_ip', type=str, default='', help="For distant debugging.")
    parser.add_argument('--server_port', type=str, default='', help="For distant debugging.")


    parser.add_argument("--resume_from_checkpoint", type=str, default='',  help="Path to checkpoint directory to resume training (loads model + optimizer + scheduler).") # extra arg to resume training from last saved checkpoint


    args = parser.parse_args()


    

    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            print("[INFO] world_size:", dist.get_world_size(), "rank:", dist.get_rank())
    except Exception:
        pass


    
    
    if os.path.exists(args.output_dir) and os.listdir(args.output_dir) and args.do_train and not args.overwrite_output_dir:
        raise ValueError("Output directory ({}) already exists and is not empty. Use --overwrite_output_dir to overcome.".format(args.output_dir))

    # Setup distant debugging if needed
    if args.server_ip and args.server_port:
        # Distant debugging - see https://code.visualstudio.com/docs/python/debugging#_attach-to-a-local-script
        import ptvsd
        print("Waiting for debugger attach")
        ptvsd.enable_attach(address=(args.server_ip, args.server_port), redirect_output=True)
        ptvsd.wait_for_attach()

    # Setup CUDA, GPU & distributed training
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.n_gpu = 1
    args.device = device

    # Setup logging
    logging.basicConfig(format = '%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                        datefmt = '%m/%d/%Y %H:%M:%S',
                        level = logging.INFO if args.local_rank in [-1, 0] else logging.WARN)
    logger.warning("Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
                    args.local_rank, device, args.n_gpu, bool(args.local_rank != -1), args.fp16)

    # Set seed
    set_seed(args)

    # Load pretrained model and tokenizer
    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()  
    config_class, model_class, _ = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.config_name if args.config_name else args.model_name_or_path,
                                          cache_dir=args.cache_dir if args.cache_dir else None)

    config.__dict__['max_entity_candidate'] = args.max_entity_candidate

    entity_vocab = load_entity_vocab(args.data_dir, ignore_bad_title=True, min_ent_count=2)
    if args.sample_distribution:
        sample_distribution = generate_vocab_distribution(entity_vocab)
    else:
        sample_distribution = None
    entity_wikid2id = {entity_vocab[x]['wiki_id']:x for x in entity_vocab}
    
    model = model_class(config, is_simple=True)
    if args.do_train:
       # lm_model_dir = "data/pre-trained_models/tiny-bert/2nd_General_TinyBERT_4L_312D"
        lm_model_dir = args.model_name_or_path

        lm_checkpoint = torch.load(lm_model_dir+"/pytorch_model.bin")
        model.load_pretrained(lm_checkpoint)
        origin_ent_embeddings = model.table.embeddings.ent_embeddings.weight.data.numpy()
        new_ent_embeddings = create_ent_embedding(args.data_dir, entity_wikid2id, origin_ent_embeddings)
        model.table.embeddings.ent_embeddings.weight.data = torch.FloatTensor(new_ent_embeddings)
        model.to(args.device)

    if args.local_rank == 0:
        torch.distributed.barrier()  

    logger.info("Training/evaluation parameters %s", args)

    


    # Training
    if args.do_train:
        if args.local_rank not in [-1, 0]:
            torch.distributed.barrier()  # only rank 0 prepares caches
        
        train_dataset = WikiEntityTableDataset(
            args.data_dir, entity_vocab, max_cell=100, max_input_tok=350, max_input_ent=150,
            src="train", max_length=[50, 10, 10], force_new=False, tokenizer=None
        )
        eval_dataset = WikiEntityTableDataset(
            args.data_dir, entity_vocab, max_cell=100, max_input_tok=350, max_input_ent=150,
            src="dev", max_length=[50, 10, 10], force_new=False, tokenizer=None
        )


        # sizes from dataset
        config.vocab_size = len(train_dataset.tokenizer)
        config.ent_vocab_size = len(train_dataset.entity_wikid2id)

        assert config.vocab_size == len(train_dataset.tokenizer) and \
            config.ent_vocab_size == len(train_dataset.entity_wikid2id), \
            "vocab size mismatch, vocab_size=%d, ent_vocab_size=%d" % (
                len(train_dataset.tokenizer), len(train_dataset.entity_wikid2id)
            )

        # --- ALIGN model's entity-dependent layers to dataset size ---
        mm  = model.module if hasattr(model, "module") else model
        emb = mm.table.embeddings

        #  Entity vocab (entity embedding table)
        true_ent_size = len(train_dataset.entity_wikid2id)
        cur_ent_size  = emb.ent_embeddings.num_embeddings

        if cur_ent_size != true_ent_size:

            config.ent_vocab_size = true_ent_size
            emb.ent_embeddings = torch.nn.Embedding(config.ent_vocab_size, config.hidden_size).to(args.device)


        # resize the entity-bias embedding used by the prediction head
        with torch.no_grad():
            model_ref = model.module if hasattr(model, "module") else model
            ent_head  = getattr(getattr(model_ref, "cls", None), "ent_predictions", None)

            if ent_head is not None and hasattr(ent_head, "bias") and isinstance(ent_head.bias, torch.nn.Embedding):
                old_bias = ent_head.bias
                old_n, dim = int(old_bias.num_embeddings), int(old_bias.embedding_dim)
                new_n = int(config.ent_vocab_size)
                if old_n != new_n:
                    print(f"[ALIGN] Resizing ent bias: {old_n} -> {new_n}")
                    pad_idx = 0 if getattr(old_bias, "padding_idx", None) is None else int(old_bias.padding_idx)
                    new_bias = torch.nn.Embedding(new_n, dim, padding_idx=pad_idx).to(old_bias.weight.device)
                    copy_n = min(old_n, new_n)
                    new_bias.weight[:copy_n].copy_(old_bias.weight[:copy_n])
                    ent_head.bias = new_bias
            else:
                for name, mod in model_ref.named_modules():
                    if isinstance(mod, torch.nn.Embedding) and ("bias" in name) and ("ent" in name):
                        old_n, dim = int(mod.num_embeddings), int(mod.embedding_dim)
                        new_n = int(config.ent_vocab_size)
                        if old_n != new_n:
                            print(f"[ALIGN] Resizing ent bias via scan ({name}): {old_n} -> {new_n}")
                            pad_idx = 0 if getattr(mod, "padding_idx", None) is None else int(mod.padding_idx)
                            new_mod = torch.nn.Embedding(new_n, dim, padding_idx=pad_idx).to(mod.weight.device)
                            copy_n = min(old_n, new_n)
                            new_mod.weight[:copy_n].copy_(mod.weight[:copy_n])
                            # replace module in-place
                            if "." in name:
                                parent = model_ref
                                parent_name, leaf = name.rsplit(".", 1)
                                for part in parent_name.split("."):
                                    parent = getattr(parent, part)
                                setattr(parent, leaf, new_mod)
                            else:
                                setattr(model_ref, name, new_mod)
                        break

        # Type vocab 
        required_type_vocab = 5
        if emb.type_embeddings.num_embeddings < required_type_vocab:
            config.type_vocab_size = required_type_vocab
            emb.type_embeddings = torch.nn.Embedding(config.type_vocab_size, config.hidden_size).to(args.device)



        if args.local_rank == 0:
            torch.distributed.barrier()

        
        global_step, tr_loss = train(
            args, config, train_dataset, model, BertTokenizer , eval_dataset=eval_dataset,
            sample_distribution=sample_distribution
        )
        logger.info(" global_step = %s, average loss = %s", global_step, tr_loss)



    '''
    # Saving best-practices: if you use save_pretrained for the model and tokenizer, you can reload them using from_pretrained()
    if args.do_train and (args.local_rank == -1 or torch.distributed.get_rank() == 0):
        # Create output directory if needed
        if not os.path.exists(args.output_dir) and args.local_rank in [-1, 0]:
            os.makedirs(args.output_dir)

        logger.info("Saving model checkpoint to %s", args.output_dir)
        # Save a trained model, configuration and tokenizer using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        model_to_save = model.module if hasattr(model, 'module') else model  # Take care of distributed/parallel training
        model_to_save.save_pretrained(args.output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(args, os.path.join(args.output_dir, 'training_args.bin'))

        # Load a trained model and vocabulary that you have fine-tuned
        model = model_class.from_pretrained(args.output_dir)
        model.to(args.device)'''


    # Evaluation
    results = {}
    if args.do_eval and args.local_rank in [-1, 0]:
        # Find latest checkpoint 
        ckpts = sorted(
            glob.glob(os.path.join(args.output_dir, "checkpoint-*")),
            key=lambda p: int(p.rsplit("-", 1)[-1])
        )
        last_ckpt = ckpts[-1] if ckpts else args.output_dir

        logger.info("Final evaluation using checkpoint: %s", last_ckpt)

        #  Load model from latest checkpoint
        from model.model import TableMaskedLM
        live_is_simple = False
        try:
            base_model = model.module if hasattr(model, "module") else model
            live_is_simple = bool(getattr(base_model.table, "is_simple", False))
        except Exception:
            pass
        eval_model = TableMaskedLM.from_pretrained(last_ckpt, is_simple=live_is_simple)
        eval_model.to(args.device)
        eval_model.eval()

        with torch.no_grad():
            result = evaluate(
                args, config, eval_dataset, eval_model,
                prefix="final",
                sample_distribution=sample_distribution  
            )

        #  Save results in same order to compare with per Epoch results
        output_eval_file = os.path.join(args.output_dir, "eval_results.txt")
        with open(output_eval_file, "w") as writer:
            for key in [
                "core_ent_eval_map",
                "ent_eval_acc",
                "ent_eval_loss",
                "ent_eval_mr",
                "tok_eval_acc",
                "tok_eval_loss",
                "core_ent_precision",
                "core_ent_recall",
                "core_ent_f1",
            ]:
                if key in result:
                    writer.write(f"{key} = {result[key]}\n")

        results.update(result)



    if args.do_analysis:
        pdb.set_trace()
        checkpoints = [args.output_dir]
        checkpoints = list(os.path.dirname(c) for c in sorted(glob.glob(args.output_dir + '/**/' + WEIGHTS_NAME, recursive=True)))
        checkpoint = checkpoints[-1]
        checkpoint = torch.load(os.path.join(checkpoint,"pytorch_model.bin"))
        output_file = open(os.path.join(args.output_dir, 'dev_analysis.txt'), 'w', encoding='utf-8')
        model.load_state_dict(checkpoint)
        model.to(args.device)
        eval_dataset = WikiEntityTableDataset(args.data_dir, entity_vocab, max_cell=100, max_input_tok=350, max_input_ent=150, src="dev", max_length = [50, 10, 10], force_new=False, tokenizer = None)
        evaluate_analysis(args, config, eval_dataset, model, output_file, sample_distribution=sample_distribution)
        output_file.close

    return results


if __name__ == "__main__":
    main()
