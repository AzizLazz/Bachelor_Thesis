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
"""PyTorch BERT model. """

from __future__ import absolute_import, division, print_function, unicode_literals

import logging
import math
import os
import sys

logger = logging.getLogger(__name__)

import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss, MultiLabelSoftMarginLoss, MultiMarginLoss, BCEWithLogitsLoss
import torch.nn.functional as F

from model.transformers.modeling_utils import PreTrainedModel, prune_linear_layer
from model.transformers.configuration_bert import BertConfig
from model.transformers.file_utils import add_start_docstrings
from model.transformers.modeling_bert import *
import pdb

logger = logging.getLogger(__name__)


# === BEGIN: unified entity CE helper (pads/trims exclusive mask) ===
def _entity_ce_from_logits_and_labels(
    logits_3d,          # [B, T_logits, C]
    labels_2d,          # [B, T_labels] with -1/out-of-range meaning "ignore"
    exclusive_mask=None # optional; any True/1 means "disallow" that (t, c)
):
    """
    Robust CE:
      • aligns time by truncating to the overlap between logits and labels
      • selects only valid labels in [0, C)
      • optionally applies an exclusive mask, padding/trimming it to [B, T_logits, C]
    """
   

    if logits_3d is None or labels_2d is None:
        return None

    assert logits_3d.dim() == 3, f"logits dim={logits_3d.dim()} expected 3"
    B, T_logits, C = logits_3d.shape
    logits = logits_3d

    # ---- align labels to logits device/dtype ----
    labels = labels_2d.to(device=logits.device, dtype=torch.long)
    if labels.size(0) != B:
        raise ValueError(f"[ENT_LOSS] batch mismatch: logits B={B}, labels B={labels.size(0)}")

    # ---- time overlap ----
    T_common = min(T_logits, labels.size(1))
    if T_common == 0:
        return logits.new_zeros((), dtype=logits.dtype)

    logits = logits[:, :T_common, :]   # [B, T_common, C]
    labels = labels[:, :T_common]      # [B, T_common]

    # ---- apply exclusive mask if provided; make it [B, T_common, C] ----
    if exclusive_mask is not None:
        m = exclusive_mask.to(device=logits.device)
        # Accept a bunch of shapes and coerce:
        # [B, Tm, Cm] or [B, Tm] or [Tm, Cm] or [Tm] or [C] or [1,1,C], etc.
        if m.dim() == 1:
            # [C] or [T] -> try to add missing dims
            if m.numel() == C:
                m = m.view(1, 1, C).expand(B, T_common, C)
            elif m.numel() == T_common:
                m = m.view(1, T_common, 1).expand(B, T_common, C)
            else:
                raise ValueError(f"[ENT_LOSS] unsupported exclusive_mask 1D shape {tuple(m.shape)}")
        elif m.dim() == 2:
            # [B, T] or [T, C] or [B, C]
            if m.shape == (B, T_common):
                m = m.unsqueeze(-1).expand(B, T_common, C)
            elif m.shape == (T_common, C):
                m = m.unsqueeze(0).expand(B, T_common, C)
            elif m.shape == (B, C):
                m = m.unsqueeze(1).expand(B, T_common, C)
            else:
                # try broadcast
                m = m.unsqueeze(0)
                m = torch.broadcast_to(m, (B, T_common, C))
        elif m.dim() >= 3:
            # First, try to bring to [B, Tm, Cm] by slicing/expanding
            # Ensure batch dim
            if m.size(0) != B:
                if m.size(0) == 1:
                    m = m.expand(B, *m.shape[1:])
                else:
                    raise ValueError(f"[ENT_LOSS] exclusive_mask batch dim {m.size(0)} != B={B}")
            # Align time dim: slice or pad to T_common
            Tm = m.size(1)
            if Tm < T_common:
                pad_t = torch.zeros((B, T_common - Tm, *m.shape[2:]), dtype=m.dtype, device=m.device)
                m = torch.cat([m, pad_t], dim=1)
            elif Tm > T_common:
                m = m[:, :T_common, ...]
            # Align candidate dim: slice or pad to C
            Cm = m.size(-1)
            if Cm < C:
                pad_c = torch.zeros((B, T_common, C - Cm), dtype=m.dtype, device=m.device)
                m = torch.cat([m, pad_c], dim=-1)
            elif Cm > C:
                m = m[..., :C]
        # finally, cast to bool and ensure exact shape
        m = m.to(dtype=torch.bool)
        if m.shape != logits.shape:
            # last chance broadcast if all dims are compatible
            m = torch.broadcast_to(m, logits.shape)

        # mask out disallowed logits
        logits = logits.masked_fill(m, float("-1e9"))

    # ---- valid targets ----
    valid = (labels >= 0) & (labels < C)          # [B, T_common]
    if not valid.any():
        return logits.new_zeros((), dtype=logits.dtype)

    # ---- flatten valid rows ----
    logits_flat = logits.reshape(-1, C)[valid.view(-1)]  # [Nvalid, C]
    labels_flat = labels.view(-1)[valid.view(-1)]        # [Nvalid]

    return nn.CrossEntropyLoss(reduction="mean")(logits_flat, labels_flat)
# === END: unified entity CE helper ===



class TableEmbeddings(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings.
    """
    def __init__(self, config):
        super(TableEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.ent_embeddings = nn.Embedding(config.ent_vocab_size, config.hidden_size, padding_idx=0).cpu()
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        # self.LayerNorm is not snake-cased to stick with TensorFlow model variable name and be able to load
        # any TensorFlow checkpoint file
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def load_pretrained(self, checkpoint, is_bert=True):
        state_dict = self.state_dict()
        if is_bert:
            # Handle both TinyBERT-style ("bert.embeddings.*") and HuggingFace BERT-style ("embeddings.*")
            if 'bert.embeddings.LayerNorm.weight' in checkpoint:
                state_dict['LayerNorm.weight'] = checkpoint['bert.embeddings.LayerNorm.weight']
                state_dict['LayerNorm.bias'] = checkpoint['bert.embeddings.LayerNorm.bias']
                state_dict['word_embeddings.weight'] = checkpoint['bert.embeddings.word_embeddings.weight']
                state_dict['position_embeddings.weight'] = checkpoint['bert.embeddings.position_embeddings.weight']
                new_type_size = state_dict['type_embeddings.weight'].shape[0]
                state_dict['type_embeddings.weight'] = checkpoint['bert.embeddings.token_type_embeddings.weight'][0].repeat(new_type_size).view(new_type_size, -1)

            elif 'embeddings.LayerNorm.weight' in checkpoint:
                state_dict['LayerNorm.weight'] = checkpoint['embeddings.LayerNorm.weight']
                state_dict['LayerNorm.bias'] = checkpoint['embeddings.LayerNorm.bias']
                state_dict['word_embeddings.weight'] = checkpoint['embeddings.word_embeddings.weight']
                state_dict['position_embeddings.weight'] = checkpoint['embeddings.position_embeddings.weight']
                new_type_size = state_dict['type_embeddings.weight'].shape[0]
                state_dict['type_embeddings.weight'] = checkpoint['embeddings.token_type_embeddings.weight'][0].repeat(new_type_size).view(new_type_size, -1)

            else:
                print("⚠️ Warning: No matching embedding weights found in checkpoint, using random init")
        else:
            for key in state_dict:
                state_dict[key] = checkpoint['table.embeddings.' + key]

        self.load_state_dict(state_dict)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_ent = None, input_ent_type = None, ent_candidates = None):
        input_tok_embeds = self.word_embeddings(input_tok)
        input_tok_pos_embeds = self.position_embeddings(input_tok_pos)
        input_tok_type_embeds = self.type_embeddings(input_tok_type)

        tok_embeddings = input_tok_embeds + input_tok_pos_embeds + input_tok_type_embeds
        tok_embeddings = self.LayerNorm(tok_embeddings)
        tok_embeddings = self.dropout(tok_embeddings)

        ent_embeddings = None
        if input_ent is not None:
            input_ent_embeds = self.ent_embeddings(input_ent)
        if input_ent_type is not None:
            input_ent_type_embeds = self.type_embeddings(input_ent_type)
            ent_embeddings = input_ent_embeds + input_ent_type_embeds
        
        if ent_embeddings is not None:
            ent_embeddings = self.LayerNorm(ent_embeddings)
            ent_embeddings = self.dropout(ent_embeddings)

        if ent_candidates is not None:
            ent_candidates_embeddings = self.ent_embeddings(ent_candidates)
        else:
            ent_candidates_embeddings = None

        return tok_embeddings, ent_embeddings, ent_candidates_embeddings

class TableHeaderEmbeddings(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings.
    """
    def __init__(self, config):
        super(TableHeaderEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0,sparse=True)
        self.header_embeddings = nn.Embedding(config.header_vocab_size, config.hidden_size, padding_idx=0,sparse=True)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        # self.LayerNorm is not snake-cased to stick with TensorFlow model variable name and be able to load
        # any TensorFlow checkpoint file
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def load_pretrained(self, checkpoint, is_bert=True):
        state_dict = self.state_dict()
        if is_bert:
            state_dict['LayerNorm.weight'] = checkpoint['bert.embeddings.LayerNorm.weight']
            state_dict['LayerNorm.bias'] = checkpoint['bert.embeddings.LayerNorm.bias']
            state_dict['word_embeddings.weight'] = checkpoint['bert.embeddings.word_embeddings.weight']
            state_dict['position_embeddings.weight'] = checkpoint['bert.embeddings.position_embeddings.weight']
            new_type_size = state_dict['type_embeddings.weight'].shape[0]
            state_dict['type_embeddings.weight'] = checkpoint['bert.embeddings.token_type_embeddings.weight'][0].repeat(new_type_size).view(new_type_size, -1)
        else:
            state_dict['LayerNorm.weight'] = checkpoint['table.embeddings.LayerNorm.weight']
            state_dict['LayerNorm.bias'] = checkpoint['table.embeddings.LayerNorm.bias']
            state_dict['word_embeddings.weight'] = checkpoint['table.embeddings.word_embeddings.weight']
            state_dict['position_embeddings.weight'] = checkpoint['table.embeddings.position_embeddings.weight']
            state_dict['type_embeddings.weight'] = checkpoint['table.embeddings.type_embeddings.weight']
        self.load_state_dict(state_dict)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_header, input_header_type):
        input_tok_embeds = self.word_embeddings(input_tok)
        input_tok_pos_embeds = self.position_embeddings(input_tok_pos)
        input_tok_type_embeds = self.type_embeddings(input_tok_type)

        tok_embeddings = input_tok_embeds + input_tok_pos_embeds + input_tok_type_embeds
        tok_embeddings = self.LayerNorm(tok_embeddings)
        tok_embeddings = self.dropout(tok_embeddings)

        header_embeddings = self.header_embeddings(input_header)
        input_header_type_embeds = self.type_embeddings(input_header_type)
        header_embeddings += input_header_type_embeds
        
        if header_embeddings is not None:
            header_embeddings = self.LayerNorm(header_embeddings)
            header_embeddings = self.dropout(header_embeddings)

        return tok_embeddings, header_embeddings

class TableHybridEmbeddings(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings.
    """
    def __init__(self, config):
        super(TableHybridEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0,sparse=False)
        self.ent_embeddings = nn.Embedding(config.ent_vocab_size, config.hidden_size, padding_idx=0,sparse=False)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.ent_mask_embedding = nn.Embedding(4, config.hidden_size, padding_idx=0)

        self.fusion = nn.Linear(2*config.hidden_size, config.hidden_size)
        if isinstance(config.hidden_act, str) or (sys.version_info[0] == 2 and isinstance(config.hidden_act, unicode)):
            self.transform_act_fn = ACT2FN[config.hidden_act]
        else:
            self.transform_act_fn = config.hidden_act
        # self.LayerNorm is not snake-cased to stick with TensorFlow model variable name and be able to load
        # any TensorFlow checkpoint file
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def load_pretrained(self, checkpoint, is_bert=True):
        state_dict = self.state_dict()
        if is_bert:
            state_dict['LayerNorm.weight'] = checkpoint['bert.embeddings.LayerNorm.weight']
            state_dict['LayerNorm.bias'] = checkpoint['bert.embeddings.LayerNorm.bias']
            state_dict['word_embeddings.weight'] = checkpoint['bert.embeddings.word_embeddings.weight']
            state_dict['position_embeddings.weight'] = checkpoint['bert.embeddings.position_embeddings.weight']
            new_type_size = state_dict['type_embeddings.weight'].shape[0]
            state_dict['type_embeddings.weight'] = checkpoint['bert.embeddings.token_type_embeddings.weight'][0].repeat(new_type_size).view(new_type_size, -1)
        else:
            for key in state_dict:
                checkpoint_key = 'table.embeddings.'+key
                if checkpoint_key in checkpoint:
                    checkpoint_tensor = checkpoint[checkpoint_key]
                    if state_dict[key].shape == checkpoint_tensor.shape:
                        state_dict[key] = checkpoint_tensor
                    else:
                        logger.warning("Size mismatch for {}: checkpoint has {} but model expects {}, keeping random initialization".format(
                            key, checkpoint_tensor.shape, state_dict[key].shape))
                else:
                    logger.warning("Key {} not found in checkpoint, keeping random initialization".format(checkpoint_key))
        self.load_state_dict(state_dict)

    def forward(self, input_tok = None, input_tok_type = None, input_tok_pos = None, input_ent_tok = None, input_ent_tok_length = None, input_ent_mask_type = None, input_ent = None, input_ent_type = None, ent_candidates = None):
        tok_embeddings = None
        if input_tok is not None:
            input_tok_embeds = self.word_embeddings(input_tok)
            input_tok_pos_embeds = self.position_embeddings(input_tok_pos)
            input_tok_type_embeds = self.type_embeddings(input_tok_type)

            tok_embeddings = input_tok_embeds + input_tok_pos_embeds + input_tok_type_embeds
            tok_embeddings = self.LayerNorm(tok_embeddings)
            tok_embeddings = self.dropout(tok_embeddings)

        if input_ent is None and input_ent_tok is None:
            return tok_embeddings, None, None

        ent_embeddings = None
        if input_ent_tok is not None:
            input_ent_tok_embeds = self.word_embeddings(input_ent_tok)
            input_ent_tok_embeds = input_ent_tok_embeds.sum(dim=-2)
            input_ent_tok_embeds = input_ent_tok_embeds/input_ent_tok_length[:,:,None]
            if input_ent_mask_type is not None:
                input_ent_mask_embeds = self.ent_mask_embedding(input_ent_mask_type)
                input_ent_tok_embeds = torch.where((input_ent_mask_type!=0)[:,:,None], input_ent_mask_embeds, input_ent_tok_embeds)
        if input_ent is not None:
                # if input_ent.is_cuda:
                #     input_ent_embeds = self.ent_embeddings(input_ent.cpu()).cuda()
                # else:
            input_ent_embeds = self.ent_embeddings(input_ent)
            if input_ent_tok is None:
                input_ent_tok_embeds = torch.zeros_like(input_ent_embeds)
        else:
            input_ent_embeds = torch.zeros_like(input_ent_tok_embeds)
        ent_embeddings = self.fusion(torch.cat([input_ent_embeds, input_ent_tok_embeds], dim=-1))
        ent_embeddings = self.transform_act_fn(ent_embeddings)
        ent_embeddings = self.LayerNorm(ent_embeddings)
        ent_embeddings = self.dropout(ent_embeddings)
        
        if input_ent_type is not None:
            input_ent_type_embeds = self.type_embeddings(input_ent_type)
            ent_embeddings += input_ent_type_embeds
                    
        if ent_embeddings is not None:
            ent_embeddings = self.LayerNorm(ent_embeddings)
            ent_embeddings = self.dropout(ent_embeddings)

        if ent_candidates is not None:
            ent_candidates_embeddings = self.ent_embeddings(ent_candidates)
        else:
            ent_candidates_embeddings = None

        return tok_embeddings, ent_embeddings, ent_candidates_embeddings

class TableELEmbeddings(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings.
    """
    def __init__(self, config):
        super(TableELEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0,sparse=True)
        self.ent_type_embeddings = nn.Embedding(config.ent_type_vocab_size, config.hidden_size, padding_idx=0,sparse=True)

        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def load_pretrained(self, checkpoint, is_bert=True):
        state_dict = self.state_dict()
        if is_bert:
            state_dict['LayerNorm.weight'] = checkpoint['bert.embeddings.LayerNorm.weight']
            state_dict['LayerNorm.bias'] = checkpoint['bert.embeddings.LayerNorm.bias']
            state_dict['word_embeddings.weight'] = checkpoint['bert.embeddings.word_embeddings.weight']
        else:
            for key in state_dict:
                if 'table.embeddings.'+key in checkpoint:
                    state_dict[key] = checkpoint['table.embeddings.'+key]
        self.load_state_dict(state_dict)

    def forward(self, cand_name=None, cand_name_length=None, cand_description=None, cand_description_length=None, cand_type=None, cand_type_length=None):
        cand_embeddings = []
        if cand_name is not None:
            cand_name_embeds = self.word_embeddings(cand_name)
            cand_name_embeds = cand_name_embeds.sum(dim=-2)
            cand_name_embeds = cand_name_embeds/cand_name_length[:,:,None]
            cand_name_embeds = self.LayerNorm(cand_name_embeds)
            cand_name_embeds = self.dropout(cand_name_embeds)
            cand_embeddings.append(cand_name_embeds)

        if cand_description is not None:
            cand_description_embeds = self.word_embeddings(cand_description)
            cand_description_embeds = cand_description_embeds.sum(dim=-2)
            cand_description_embeds = cand_description_embeds/cand_description_length[:,:,None]
            cand_description_embeds = self.LayerNorm(cand_description_embeds)
            cand_description_embeds = self.dropout(cand_description_embeds)
            cand_embeddings.append(cand_description_embeds)

        if cand_type is not None:
            cand_type_embeds = self.ent_type_embeddings(cand_type)
            cand_type_embeds = cand_type_embeds.sum(dim=-2)
            cand_type_embeds = cand_type_embeds/cand_type_length[:,:,None]
            cand_type_embeds = self.LayerNorm(cand_type_embeds)
            cand_type_embeds = self.dropout(cand_type_embeds)
            cand_embeddings.append(cand_type_embeds)

        cand_embeddings = torch.cat(cand_embeddings, dim=-1)

        return cand_embeddings


class TableLayer(nn.Module):
    def __init__(self, config):
        super(TableLayer, self).__init__()
        self.tok_attention = BertAttention(config)
        self.tok_intermediate = BertIntermediate(config)
        self.tok_output = BertOutput(config)
        self.ent_attention = BertAttention(config)
        self.ent_intermediate = BertIntermediate(config)
        self.ent_output = BertOutput(config)

    def forward(self, tok_hidden_states, tok_attention_mask, ent_hidden_states, ent_attention_mask):
        tok_self_attention_outputs = self.tok_attention(tok_hidden_states, encoder_hidden_states=torch.cat([tok_hidden_states, ent_hidden_states], dim=1), encoder_attention_mask=tok_attention_mask)
        tok_attention_output = tok_self_attention_outputs[0]
        tok_outputs = tok_self_attention_outputs[1:]
        tok_intermediate_output = self.tok_intermediate(tok_attention_output)
        tok_layer_output = self.tok_output(tok_intermediate_output, tok_attention_output)
        tok_outputs = (tok_layer_output,) + tok_outputs

        ent_self_attention_outputs = self.ent_attention(ent_hidden_states, encoder_hidden_states=torch.cat([tok_hidden_states, ent_hidden_states], dim=1), encoder_attention_mask=ent_attention_mask)
        ent_attention_output = ent_self_attention_outputs[0]
        ent_outputs = ent_self_attention_outputs[1:]
        ent_intermediate_output = self.ent_intermediate(ent_attention_output)
        ent_layer_output = self.ent_output(ent_intermediate_output, ent_attention_output)
        ent_outputs = (ent_layer_output,) + ent_outputs
        
        return tok_outputs, ent_outputs


class TableEncoder(nn.Module):
    def __init__(self, config):
        super(TableEncoder, self).__init__()
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.layer = nn.ModuleList([TableLayer(config) for _ in range(config.num_hidden_layers)])

    def load_pretrained(self, checkpoint):
        raise NotImplementedError

    def forward(self, tok_hidden_states, tok_attention_mask, ent_hidden_states, ent_attention_mask):
        tok_all_hidden_states = ()
        tok_all_attentions = ()
        ent_all_hidden_states = ()
        ent_all_attentions = ()
        for i, layer_module in enumerate(self.layer):
            if self.output_hidden_states:
                tok_all_hidden_states = tok_all_hidden_states + (tok_hidden_states,)
                ent_all_hidden_states = ent_all_hidden_states + (ent_hidden_states,)

            tok_layer_outputs, ent_layer_outputs = layer_module(tok_hidden_states, tok_attention_mask, ent_hidden_states, ent_attention_mask)
            tok_hidden_states = tok_layer_outputs[0]
            ent_hidden_states = ent_layer_outputs[0]

            if self.output_attentions:
                tok_all_attentions = tok_all_attentions + (tok_layer_outputs[1],)
                ent_all_attentions = ent_all_attentions + (ent_layer_outputs[1],)

        # Add last layer
        if self.output_hidden_states:
            tok_all_hidden_states = tok_all_hidden_states + (tok_hidden_states,)
            ent_all_hidden_states = ent_all_hidden_states + (ent_hidden_states,)

        tok_outputs = (tok_hidden_states,)
        ent_outputs = (ent_hidden_states,)
        if self.output_hidden_states:
            tok_outputs = tok_outputs + (tok_all_hidden_states,)
            ent_outputs = ent_outputs + (ent_all_hidden_states,)
        if self.output_attentions:
            tok_outputs = tok_outputs + (tok_all_attentions,)
            ent_outputs = ent_outputs + (ent_all_attentions,)
        return tok_outputs, ent_outputs  # last-layer hidden state, (all hidden states), (all attentions)

class TableLayerSimple(nn.Module):
    def __init__(self, config):
        super(TableLayerSimple, self).__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, tok_hidden_states=None, tok_attention_mask=None,
                ent_hidden_states=None, ent_attention_mask=None):
        tok_outputs, ent_outputs = (None, None), (None, None)

        # lengths
        T_tok = tok_hidden_states.size(1) if tok_hidden_states is not None else 0
        T_ent = ent_hidden_states.size(1) if ent_hidden_states is not None else 0

        # ---- Token branch ----
        if tok_hidden_states is not None:
            if ent_hidden_states is not None:
                # concat tokens + entities
                enc_states = torch.cat([tok_hidden_states, ent_hidden_states], dim=1)  # [B, T_tok+T_ent, H]

                # build key-only masks -> [B,1,1,T_tok] / [B,1,1,T_ent]
                tok_key_mask = tok_attention_mask[:, :, :1, :T_tok] if tok_attention_mask is not None else None
                ent_key_mask = ent_attention_mask[:, :, :1, :T_ent] if ent_attention_mask is not None else None

                # handle accidental 5D masks
                if tok_key_mask is not None and tok_key_mask.dim() == 5:
                    tok_key_mask = tok_key_mask.squeeze(2)
                if ent_key_mask is not None and ent_key_mask.dim() == 5:
                    ent_key_mask = ent_key_mask.squeeze(2)

                if tok_key_mask is not None:
                    tok_key_mask = tok_key_mask.view(tok_key_mask.size(0), 1, 1, -1)
                if ent_key_mask is not None:
                    ent_key_mask = ent_key_mask.view(ent_key_mask.size(0), 1, 1, -1)

                if tok_key_mask is not None and ent_key_mask is not None:
                    enc_mask = torch.cat([tok_key_mask, ent_key_mask], dim=-1)  # [B,1,1,T_tok+T_ent]
                elif tok_key_mask is not None:
                    enc_mask = tok_key_mask
                elif ent_key_mask is not None:
                    enc_mask = ent_key_mask
                else:
                    enc_mask = None

                # IMPORTANT: pass combined mask as attention_mask, not encoder_attention_mask
                tok_self_attention_outputs = self.attention(
                    tok_hidden_states,
                    attention_mask=enc_mask,              # <- use combined mask here
                    encoder_hidden_states=enc_states,
                    encoder_attention_mask=None
                )
            else:
                # only tokens (pure self-attention)
                tok_self_mask = tok_attention_mask[:, :, :, :T_tok] if tok_attention_mask is not None else None
                tok_key_only = tok_attention_mask[:, :, :1, :T_tok] if tok_attention_mask is not None else None
                tok_self_attention_outputs = self.attention(
                    tok_hidden_states,
                    attention_mask=tok_self_mask,
                    encoder_hidden_states=tok_hidden_states,
                    encoder_attention_mask=tok_key_only
                )

            tok_attention_output = tok_self_attention_outputs[0]
            tok_outputs = tok_self_attention_outputs[1:]
            tok_intermediate_output = self.intermediate(tok_attention_output)
            tok_layer_output = self.output(tok_intermediate_output, tok_attention_output)
            tok_outputs = (tok_layer_output,) + tok_outputs

        # ---- Entity branch ----
        if ent_hidden_states is not None:
            if tok_hidden_states is not None:
                enc_states = torch.cat([tok_hidden_states, ent_hidden_states], dim=1)

                tok_key_mask = tok_attention_mask[:, :, :1, :T_tok] if tok_attention_mask is not None else None
                ent_key_mask = ent_attention_mask[:, :, :1, :T_ent] if ent_attention_mask is not None else None

                if tok_key_mask is not None and tok_key_mask.dim() == 5:
                    tok_key_mask = tok_key_mask.squeeze(2)
                if ent_key_mask is not None and ent_key_mask.dim() == 5:
                    ent_key_mask = ent_key_mask.squeeze(2)

                if tok_key_mask is not None:
                    tok_key_mask = tok_key_mask.view(tok_key_mask.size(0), 1, 1, -1)
                if ent_key_mask is not None:
                    ent_key_mask = ent_key_mask.view(ent_key_mask.size(0), 1, 1, -1)

                if tok_key_mask is not None and ent_key_mask is not None:
                    enc_mask = torch.cat([tok_key_mask, ent_key_mask], dim=-1)
                elif tok_key_mask is not None:
                    enc_mask = tok_key_mask
                elif ent_key_mask is not None:
                    enc_mask = ent_key_mask
                else:
                    enc_mask = None

                # IMPORTANT: pass combined mask as attention_mask, not encoder_attention_mask
                ent_self_attention_outputs = self.attention(
                    ent_hidden_states,
                    attention_mask=enc_mask,              # <- use combined mask here
                    encoder_hidden_states=enc_states,
                    encoder_attention_mask=None
                )
            else:
                ent_self_mask = ent_attention_mask[:, :, :, :T_ent] if ent_attention_mask is not None else None
                ent_key_only = ent_attention_mask[:, :, :1, :T_ent] if ent_attention_mask is not None else None
                ent_self_attention_outputs = self.attention(
                    ent_hidden_states,
                    attention_mask=ent_self_mask,
                    encoder_hidden_states=ent_hidden_states,
                    encoder_attention_mask=ent_key_only
                )

            ent_attention_output = ent_self_attention_outputs[0]
            ent_outputs = ent_self_attention_outputs[1:]
            ent_intermediate_output = self.intermediate(ent_attention_output)
            ent_layer_output = self.output(ent_intermediate_output, ent_attention_output)
            ent_outputs = (ent_layer_output,) + ent_outputs

        return tok_outputs, ent_outputs



class TableEncoderSimple(nn.Module):
    def __init__(self, config):
        super(TableEncoderSimple, self).__init__()
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.layer = nn.ModuleList([TableLayerSimple(config) for _ in range(config.num_hidden_layers)])

    def load_pretrained(self, checkpoint, is_bert=True):
        state_dict = self.state_dict()
        if is_bert:
            for x in state_dict:
                if 'bert.encoder.' + x in checkpoint:
                    state_dict[x] = checkpoint['bert.encoder.' + x]
                elif 'encoder.' + x in checkpoint:
                    state_dict[x] = checkpoint['encoder.' + x]
                else:
                    print(f"⚠️ Warning: key {x} not found in checkpoint, using random init")
                print('load %s <- %s'%(x, 'bert.encoder.'+x))
        else:
            for x in state_dict:
                state_dict[x] = checkpoint['table.encoder.'+x]
        self.load_state_dict(state_dict)

    def forward(self, tok_hidden_states=None, tok_attention_mask=None, ent_hidden_states=None, ent_attention_mask=None):
        tok_all_hidden_states = ()
        tok_all_attentions = ()
        ent_all_hidden_states = ()
        ent_all_attentions = ()
        for i, layer_module in enumerate(self.layer):
            if self.output_hidden_states:
                tok_all_hidden_states = tok_all_hidden_states + (tok_hidden_states,)
                ent_all_hidden_states = ent_all_hidden_states + (ent_hidden_states,)

            tok_layer_outputs, ent_layer_outputs = layer_module(tok_hidden_states, tok_attention_mask, ent_hidden_states, ent_attention_mask)
            tok_hidden_states = tok_layer_outputs[0]
            ent_hidden_states = ent_layer_outputs[0]

            if self.output_attentions:
                tok_all_attentions = tok_all_attentions + (tok_layer_outputs[1],)
                ent_all_attentions = ent_all_attentions + (ent_layer_outputs[1],)

        # Add last layer
        if self.output_hidden_states:
            tok_all_hidden_states = tok_all_hidden_states + (tok_hidden_states,)
            ent_all_hidden_states = ent_all_hidden_states + (ent_hidden_states,)

        tok_outputs = (tok_hidden_states,)
        ent_outputs = (ent_hidden_states,)
        if self.output_hidden_states:
            tok_outputs = tok_outputs + (tok_all_hidden_states,)
            ent_outputs = ent_outputs + (ent_all_hidden_states,)
        if self.output_attentions:
            tok_outputs = tok_outputs + (tok_all_attentions,)
            ent_outputs = ent_outputs + (ent_all_attentions,)
        return tok_outputs, ent_outputs  # last-layer hidden state, (all hidden states), (all attentions)



class TableLMSubPredictionHead(nn.Module):
    """
    only make prediction for a subset of candidates
    """
    def __init__(self, config, output_dim=None, use_bias=True):
        super(TableLMSubPredictionHead, self).__init__()
        self.transform = BertPredictionHeadTransform(config, output_dim=output_dim)
        if use_bias:
            self.bias = nn.Embedding.from_pretrained(torch.zeros(config.ent_vocab_size, 1), freeze=False)
        else:
            self.bias = None

    def forward(self, hidden_states, candidates, candidates_embeddings, return_hidden=False):
        # project hidden states
        hidden_states = self.transform(hidden_states)
        #print("[DEBUG ent_predictions] hidden_states:", hidden_states.shape)
        #print("[DEBUG ent_predictions] candidates_embeddings:", candidates_embeddings.shape)

        # ensure candidates_embeddings is 4D: [B, T, C, H]
        if candidates_embeddings.dim() == 3:
            # reshape [B, C, H] → [B, 1, C, H]
            candidates_embeddings = candidates_embeddings.unsqueeze(1)

        # compute scores with batched matmul
        hidden_states_exp = hidden_states.unsqueeze(2)                    # [B, T, 1, H]
        candidates_embeddings_T = candidates_embeddings.transpose(2, 3)    # [B, T, H, C]
        scores = torch.matmul(hidden_states_exp, candidates_embeddings_T).squeeze(2)  # [B, T, C]

        # add bias if enabled
        if self.bias is not None:
            if candidates.dim() == 2:
                # candidates: [B, C] → bias: [B, C] → broadcast over T
                bias_scores = self.bias(candidates).squeeze(-1)           # [B, C]
                bias_scores = bias_scores.unsqueeze(1).expand(             # [B, 1, C] → [B, T, C]
                    -1, hidden_states.size(1), -1
                )
            elif candidates.dim() == 3:
                # candidates: [B, T, C]
                bias_scores = self.bias(candidates).squeeze(-1)           # [B, T, C]
            else:
                raise RuntimeError(f"Unexpected candidates shape {tuple(candidates.shape)}")

            scores = scores + bias_scores

        if return_hidden:
            return scores, hidden_states
        else:
            return scores




class TableMLMHead(nn.Module):
    def __init__(self, config):
        super(TableMLMHead, self).__init__()
        self.tok_predictions = BertLMPredictionHead(config)
        self.ent_predictions = TableLMSubPredictionHead(config)

    def load_pretrained(self, checkpoint):
        state_dict = self.state_dict()
        for x in state_dict:
            if x.find('tok_predictions') != -1:
                state_dict[x] = checkpoint['cls.' + x[4:]]
                print('load %s <- %s' % (x, 'cls.' + x[4:]))
            elif x.find('bias') == -1:
                state_dict[x] = checkpoint['cls.' + x[4:]]
                print('load %s <- %s' % (x, 'cls.' + x[4:]))
        self.load_state_dict(state_dict)

    def forward(
        self,
        tok_sequence_output,
        ent_sequence_output,
        ent_candidates,
        ent_candidates_embeddings,
        tok_labels: torch.Tensor = None,   # optional; kept for convenience
        ent_labels: torch.Tensor = None    # optional; enables safe CE here
    ):
        """
        Returns:
            tok_prediction_scores: [B, T_tok, V_tok]
            ent_prediction_scores: [B, T_ent, C]

        If tok_labels / ent_labels are provided, this method will ALSO compute:
            self.tok_mlm_loss (CrossEntropy with ignore_index=-100)
            self.ent_mlm_loss (CrossEntropy with ignore_index=-100 and
                               automatic remap of any negative labels to -100)
        These losses are stored on the module as attributes; the return
        signature remains the two score tensors to preserve compatibility.
        """
        # Scores
        tok_prediction_scores = self.tok_predictions(tok_sequence_output)                 # [B, T_tok, V_tok]
        ent_prediction_scores = self.ent_predictions(ent_sequence_output,
                                                     ent_candidates,
                                                     ent_candidates_embeddings)          # [B, T_ent, C]

        # ---- OPTIONAL: compute token MLM loss safely (if labels provided) ----
        self.tok_mlm_loss = None
        if tok_labels is not None:
            # map any negatives to -100 and use ignore_index=-100
            tok_targets = tok_labels.clone()
            tok_targets[tok_targets < 0] = -100
            tok_scores_flat = tok_prediction_scores.reshape(-1, tok_prediction_scores.size(-1))
            tok_targets_flat = tok_targets.reshape(-1)
            self.tok_mlm_loss = torch.nn.CrossEntropyLoss(ignore_index=-100)(tok_scores_flat, tok_targets_flat)

        # ---- OPTIONAL: compute entity MLM loss safely (if labels provided) ----
        self.ent_mlm_loss = None
        if ent_labels is not None:
            # map any negatives (padding/ignore) to -100 so CE ignores them
            ent_targets = ent_labels.clone()
            ent_targets[ent_targets < 0] = -100

            # Flatten to [N, C] vs [N]
            ent_scores_flat = ent_prediction_scores.reshape(-1, ent_prediction_scores.size(-1))
            ent_targets_flat = ent_targets.reshape(-1)

            # IMPORTANT: ignore_index must match the value we set above (-100)
            self.ent_mlm_loss = torch.nn.CrossEntropyLoss(ignore_index=-100)(ent_scores_flat, ent_targets_flat)

        # Preserve original return signature
        return tok_prediction_scores, ent_prediction_scores

class TableELHead(nn.Module):
    def __init__(self, config):
        super(TableELHead, self).__init__()
        if config.mode == 0:
            self.ent_predictions = TableLMSubPredictionHead(config, output_dim=3*config.hidden_size, use_bias=False)
        else:
            self.ent_predictions = TableLMSubPredictionHead(config, output_dim=2*config.hidden_size, use_bias=False)

    def load_pretrained(self, checkpoint, is_bert=False):
        pass
    
    def forward(self, ent_sequence_output, ent_candidates_embeddings):
        ent_prediction_scores = self.ent_predictions(ent_sequence_output, None, ent_candidates_embeddings)
        return ent_prediction_scores

class TableCERHead(nn.Module):
    def __init__(self, config):
        super(TableCERHead, self).__init__()
        self.ent_predictions = TableLMSubPredictionHead(config)

    def load_pretrained(self, checkpoint):
        state_dict = self.state_dict()
        for x in state_dict:
            state_dict[x] = checkpoint['cls.'+x]
        self.load_state_dict(state_dict)
    
    def forward(self, ent_sequence_output, ent_candidates, ent_candidates_embeddings):
        ent_sequence_output = ent_sequence_output[:,None,:]
        ent_prediction_scores = self.ent_predictions(ent_sequence_output, ent_candidates, ent_candidates_embeddings)
        return ent_prediction_scores

class TableHRHead(nn.Module):
    def __init__(self, config):
        super(TableHRHead, self).__init__()
        self.transform = BertPredictionHeadTransform(config)

        # The output weights are the same as the input embeddings, but there is
        # an output-only bias for each token.
        self.decoder = nn.Linear(config.hidden_size,
                                 config.header_vocab_size,
                                 bias=True)

        # self.bias = nn.Parameter(torch.zeros(config.header_vocab_size))

    def load_pretrained(self, checkpoint, is_bert=False):
        state_dict = self.state_dict()
        if is_bert:
            for x in state_dict:
                if 'transform' in x:
                    state_dict[x] = checkpoint['cls.predictions.'+x]
        else:
            for x in state_dict:
                if 'transform' in x:
                    state_dict[x] = checkpoint['cls.tok_predictions.'+x]
        self.load_state_dict(state_dict)
    
    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        hidden_states = self.decoder(hidden_states) #+ self.bias
        return hidden_states

class TableModel(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(TableModel, self).__init__(config)
        self.is_simple = is_simple
        self.config = config

        self.embeddings = TableEmbeddings(config)
        if is_simple:
            self.encoder = TableEncoderSimple(config)
        else:
            self.encoder = TableEncoder(config)

        self.init_weights()

    def load_pretrained(self, checkpoint, is_bert=True):
        self.embeddings.load_pretrained(checkpoint, is_bert=is_bert)
        self.encoder.load_pretrained(checkpoint, is_bert=is_bert)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, word_embedding_matrix, ent_embedding_matrix):
        assert self.embeddings.word_embeddings.weight.shape == word_embedding_matrix.shape
        assert self.embeddings.ent_embeddings.weight.shape == ent_embedding_matrix.shape
        self.embeddings.word_embeddings.weight.data = word_embedding_matrix
        self.embeddings.ent_embeddings.weight.data = ent_embedding_matrix

    def _prune_heads(self, heads_to_prune):
        """ Prunes heads of the model.
            heads_to_prune: dict of {layer_num: list of heads to prune in this layer}
            See base class PreTrainedModel
        """
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_tok=None, input_tok_type=None, input_tok_pos=None, input_tok_mask=None,
        input_ent=None, input_ent_type=None, input_ent_mask=None, ent_candidates=None
    ):
        # -- Embeddings first (give us dtype/device) --
        tok_embedding_output, ent_embedding_output, ent_candidates_embeddings = self.embeddings(
            input_tok, input_tok_type, input_tok_pos,
            input_ent, input_ent_type, ent_candidates
        )  # ent_pos ignored (all zeros)

        dtype  = tok_embedding_output.dtype
        device = tok_embedding_output.device

        # ---- Helpers to build/resize additive masks ----
        def make_keypad_mask(mask, *, target_len=None):
            """
            Convert:
            [B,S]   -> [B,1,1,S] additive mask
            [B,Q,S] -> reduce over Q, -> [B,1,1,S] additive mask
            [B,1,1,S] -> pass-through
            If target_len is set, slice or pad the last dim to match it.
            """
            if mask is None:
                if target_len is None:
                    return None
                # build "keep-all" of the right size (zeros == keep)
                return torch.zeros((mask_bsz, 1, 1, target_len), dtype=dtype, device=device)  # type: ignore

            # put on correct device/dtype
            m = mask.to(device=device)

            if m.dim() == 4:
                out = m.to(dtype=dtype)
            elif m.dim() == 3:
                # [B,Q,S] -> keep a key if ANY query sees it
                key_keep = (m.max(dim=1).values > 0).to(dtype)      # [B,S]
                out = (1.0 - key_keep).unsqueeze(1).unsqueeze(2) * -10000.0
            elif m.dim() == 2:
                key_keep = (m > 0).to(dtype)                        # [B,S]
                out = (1.0 - key_keep).unsqueeze(1).unsqueeze(2) * -10000.0
            else:
                raise ValueError(f"Unsupported mask shape: {tuple(m.shape)}")

            if target_len is not None:
                s = out.size(-1)
                if s > target_len:
                    out = out[..., :target_len]
                elif s < target_len:
                    pad = torch.full(
                        out.shape[:-1] + (target_len - s,),
                        -10000.0, dtype=out.dtype, device=out.device
                    )
                    out = torch.cat([out, pad], dim=-1)
            return out

        # we need batch size for the "keep-all" fallback when mask is None
        mask_bsz = tok_embedding_output.size(0)

        # We will create masks *after* we know the exact key length the encoder will use.
        # Compute the per-branch key lengths from the actual hidden states:
        # (These are already batch-max padded, so they’re consistent within the batch.)
        tok_len = tok_embedding_output.size(1)
        ent_len = ent_embedding_output.size(1)
        key_len = tok_len + ent_len  # length of cat(tok, ent) used in cross-attention

        # Build additive masks and **force** them to match key_len.
        # For token queries attending to keys [tok+ent], use input_tok_mask.
        # For entity queries attending to keys [tok+ent], use input_ent_mask.
        extended_input_tok_mask = make_keypad_mask(input_tok_mask, target_len=key_len)
        extended_input_ent_mask = make_keypad_mask(input_ent_mask, target_len=key_len)

        # ---- Encode (your encoder expects additive masks [B,1,1,S]) ----
        tok_encoder_outputs, ent_encoder_outputs = self.encoder(
            tok_embedding_output, extended_input_tok_mask,
            ent_embedding_output,  extended_input_ent_mask
        )

        tok_sequence_output = tok_encoder_outputs[0]
        ent_sequence_output = ent_encoder_outputs[0]

        tok_outputs = (tok_sequence_output,) + tok_encoder_outputs[1:]  # add hidden_states/attentions if present
        ent_outputs = (ent_sequence_output,) + ent_encoder_outputs[1:]

        return tok_outputs, ent_outputs, ent_candidates_embeddings




class HybridTableModel(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableModel, self).__init__(config)
        self.is_simple = is_simple
        self.config = config

        self.embeddings = TableHybridEmbeddings(config)
        if is_simple:
            self.encoder = TableEncoderSimple(config)
        else:
            self.encoder = TableEncoder(config)

        self.init_weights()

    def load_pretrained(self, checkpoint, is_bert=True):
        self.embeddings.load_pretrained(checkpoint, is_bert=is_bert)
        self.encoder.load_pretrained(checkpoint, is_bert=is_bert)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, word_embedding_matrix, ent_embedding_matrix):
        assert self.embeddings.word_embeddings.weight.shape == word_embedding_matrix.shape
        assert self.embeddings.ent_embeddings.weight.shape == ent_embedding_matrix.shape
        self.embeddings.word_embeddings.weight.data = word_embedding_matrix
        self.embeddings.ent_embeddings.weight.data = ent_embedding_matrix

    def _prune_heads(self, heads_to_prune):
        """ Prunes heads of the model.
            heads_to_prune: dict of {layer_num: list of heads to prune in this layer}
            See base class PreTrainedModel
        """
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(self, input_tok = None, input_tok_type = None, input_tok_pos = None, input_tok_mask = None,
                input_ent_tok = None, input_ent_tok_length = None, input_ent_mask_type = None,
                input_ent = None, input_ent_type = None, input_ent_mask = None, ent_candidates = None):
        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        # Since attention_mask is 1.0 for positions we want to attend and 0.0 for
        # masked positions, this operation will create a tensor which is 0.0 for
        # positions we want to attend and -10000.0 for masked positions.
        # Since we are adding it to the raw scores before the softmax, this is
        # effectively the same as removing these entirely.
        extended_input_tok_mask, extended_input_ent_mask = None, None
        if input_tok_mask is not None:
            extended_input_tok_mask = input_tok_mask[:, None, :, :]
            # Use float32 dtype instead of next(self.parameters()).dtype to avoid StopIteration
            extended_input_tok_mask = extended_input_tok_mask.to(dtype=torch.float32)
            extended_input_tok_mask = (1.0 - extended_input_tok_mask) * -10000.0
        if input_ent_mask is not None:
            extended_input_ent_mask = input_ent_mask[:, None, :, :]
            # Use float32 dtype instead of next(self.parameters()).dtype to avoid StopIteration
            extended_input_ent_mask = extended_input_ent_mask.to(dtype=torch.float32)
            extended_input_ent_mask = (1.0 - extended_input_ent_mask) * -10000.0

        tok_embedding_output, ent_embedding_output, ent_candidates_embeddings = self.embeddings(input_tok, input_tok_type, input_tok_pos, input_ent_tok, input_ent_tok_length, input_ent_mask_type, input_ent, input_ent_type, ent_candidates) #disgard ent_pos since they are all 0
        tok_encoder_outputs, ent_encoder_outputs = self.encoder(tok_embedding_output, extended_input_tok_mask, ent_embedding_output, extended_input_ent_mask)
        tok_sequence_output = tok_encoder_outputs[0]
        ent_sequence_output = ent_encoder_outputs[0]

        tok_outputs = (tok_sequence_output, ) + tok_encoder_outputs[1:]  # add hidden_states and attentions if they are here
        ent_outputs = (ent_sequence_output, ) + ent_encoder_outputs[1:]
        return tok_outputs, ent_outputs, ent_candidates_embeddings  # sequence_output, (hidden_states), (attentions)



class TableHeaderModel(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(TableHeaderModel, self).__init__(config)
        self.is_simple = is_simple
        self.config = config

        self.embeddings = TableHeaderEmbeddings(config)
        if is_simple:
            self.encoder = TableEncoderSimple(config)
        else:
            self.encoder = TableEncoder(config)

        self.init_weights()

    def load_pretrained(self, checkpoint, is_bert=True):
        self.embeddings.load_pretrained(checkpoint, is_bert=is_bert)
        self.encoder.load_pretrained(checkpoint, is_bert=is_bert)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, word_embedding_matrix, header_embedding_matrix):
        assert self.embeddings.word_embeddings.weight.shape == word_embedding_matrix.shape
        assert self.embeddings.header_embeddings.weight.shape == header_embedding_matrix.shape
        self.embeddings.word_embeddings.weight.data = word_embedding_matrix
        self.embeddings.header_embeddings.weight.data = header_embedding_matrix
    
    def set_header_embeddings(self, header_embedding_matrix):
        assert self.embeddings.header_embeddings.weight.shape == header_embedding_matrix.shape
        self.embeddings.header_embeddings.weight.data = header_embedding_matrix

    def _prune_heads(self, heads_to_prune):
        """ Prunes heads of the model.
            heads_to_prune: dict of {layer_num: list of heads to prune in this layer}
            See base class PreTrainedModel
        """
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(self, input_tok, input_tok_type, input_tok_pos,
                input_header, input_header_type, input_mask):
        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        # Since attention_mask is 1.0 for positions we want to attend and 0.0 for
        # masked positions, this operation will create a tensor which is 0.0 for
        # positions we want to attend and -10000.0 for masked positions.
        # Since we are adding it to the raw scores before the softmax, this is
        # effectively the same as removing these entirely.
        # pdb.set_trace()
        extended_input_mask = input_mask[:, None, :, :]
        extended_input_mask = extended_input_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_input_mask = (1.0 - extended_input_mask) * -10000.0

        tok_embedding_output, header_embedding_output = self.embeddings(input_tok, input_tok_type, input_tok_pos, input_header, input_header_type) #disgard header_pos since they are all 0
        tok_encoder_outputs, _ = self.encoder(torch.cat([tok_embedding_output, header_embedding_output], dim=1), extended_input_mask)
        tok_sequence_output = tok_encoder_outputs[0]

        tok_outputs = (tok_sequence_output, ) + tok_encoder_outputs[1:]  # add hidden_states and attheaderions if they are here
        return tok_outputs  # sequence_output, (hidden_states), (attentions)

class TableMaskedLM(BertPreTrainedModel):


    def resize_entity_vocab(self, new_size: int):
        """
        Resize entity embedding table and the entity prediction decoder to match new_size.
        Keeps existing weights where possible.
        """
        # --- 1) Resize entity embeddings ---
        ent_emb = self.table.embeddings.ent_embeddings
        if ent_emb.num_embeddings != new_size:
            new_ent_emb = nn.Embedding(new_size, ent_emb.embedding_dim)
            new_ent_emb.to(ent_emb.weight.device)
            # copy overlap
            ncopy = min(ent_emb.num_embeddings, new_size)
            with torch.no_grad():
                new_ent_emb.weight[:ncopy].copy_(ent_emb.weight[:ncopy])
            self.table.embeddings.ent_embeddings = new_ent_emb

        # --- 2) Resize entity prediction decoder (if it exists and is Linear) ---
        if hasattr(self, "cls") and hasattr(self.cls, "ent_predictions") and hasattr(self.cls.ent_predictions, "decoder"):
            dec = self.cls.ent_predictions.decoder
            if isinstance(dec, nn.Linear) and dec.out_features != new_size:
                new_dec = nn.Linear(dec.in_features, new_size, bias=True)
                new_dec.to(dec.weight.device)
                ncopy = min(dec.out_features, new_size)
                with torch.no_grad():
                    new_dec.weight[:ncopy].copy_(dec.weight[:ncopy])
                    new_dec.bias[:ncopy].copy_(dec.bias[:ncopy])
                self.cls.ent_predictions.decoder = new_dec

        # keep config in sync
        if hasattr(self, "config"):
            self.config.ent_vocab_size = new_size



    def __init__(self, config, is_simple=False):
        super(TableMaskedLM, self).__init__(config)

        self.table = TableModel(config, is_simple)
        self.cls = TableMLMHead(config)

        self.init_weights()

    def get_output_embeddings(self):
        return self.cls.tok_predictions.decoder
    
    def tie_weights(self):
        """ Make sure we are sharing the input and output embeddings.
            Export to TorchScript can't handle parameter sharing so we are cloning them instead.
        """
        tok_output_embeddings = self.get_output_embeddings()
        tok_input_embeddings = self.table.get_input_embeddings()
        if tok_output_embeddings is not None:
            self._tie_or_clone_weights(tok_output_embeddings, tok_input_embeddings)

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint)
        self.cls.load_pretrained(checkpoint)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent, input_ent_type, input_ent_mask, ent_candidates,
                tok_masked_lm_labels, ent_masked_lm_labels, exclusive_ent_mask=None):
        tok_outputs, ent_outputs, ent_candidates_embeddings = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent, input_ent_type, input_ent_mask, ent_candidates)

        tok_sequence_output = tok_outputs[0]
        ent_sequence_output = ent_outputs[0]
        tok_prediction_scores, ent_prediction_scores = self.cls(tok_sequence_output, ent_sequence_output, ent_candidates, ent_candidates_embeddings)

        tok_outputs = (tok_prediction_scores,) + tok_outputs[1:]  # Add hidden states and attention if they are here
        ent_outputs = (ent_prediction_scores,) + ent_outputs[1:]

        # Although this may seem awkward, BertForMaskedLM supports two scenarios:
        # 1. If a tensor that contains the indices of masked labels is provided,
        #    the cross-entropy is the MLM cross-entropy that measures the likelihood
        #    of predictions for masked words.
        # 2. If `lm_labels` is provided we are in a causal scenario where we
        #    try to predict the next token for each input in the decoder.
        # pdb.set_trace()




        # ---------------- TOKEN MLM LOSS (robust) ----------------
        if tok_masked_lm_labels is not None:
            # logits: [B, T_tok_model, Vtok]
            logits_tok = tok_prediction_scores
            Vtok = int(logits_tok.size(-1))
            B_tok, T_tok_model, _ = logits_tok.size()

            # labels: [B, T_tok_labels] -> align to model length
            labels_tok = tok_masked_lm_labels
            assert labels_tok.size(0) == B_tok, "token labels batch size mismatch"

            T_tok_labels = labels_tok.size(1)
            if T_tok_labels > T_tok_model:
                labels_tok = labels_tok[:, :T_tok_model]
            elif T_tok_labels < T_tok_model:
                pad = labels_tok.new_full((B_tok, T_tok_model - T_tok_labels), -100)
                labels_tok = torch.cat([labels_tok, pad], dim=1)

            # flatten & guard
            logits_tok_flat = logits_tok.contiguous().view(-1, Vtok)                 # [B*T, Vtok]
            labels_tok_flat = labels_tok.contiguous().view(-1).to(torch.long)        # [B*T]
            labels_tok_flat = labels_tok_flat.to(logits_tok_flat.device)

            valid_tok = (labels_tok_flat >= 0) & (labels_tok_flat < Vtok)
            labels_tok_flat = torch.where(valid_tok, labels_tok_flat,
                                        torch.full_like(labels_tok_flat, -100))

            tok_loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="mean")
            tok_masked_lm_loss = tok_loss_fct(logits_tok_flat, labels_tok_flat)

            # keep convention: prepend token loss to token outputs
            tok_outputs = (tok_masked_lm_loss,) + tok_outputs








        # --------------------- ENTITY MLM LOSS (robust) --------------------
        if ent_masked_lm_labels is not None:
            # ent_prediction_scores: [B, T_ent, C]
            C = ent_prediction_scores.size(-1)  # <— define C from logits

            # flatten logits/labels
            logits_ent_flat = ent_prediction_scores.contiguous().view(-1, C)      # [B*T_ent, C]
            labels_ent_flat = ent_masked_lm_labels.contiguous().view(-1)          # [B*T_ent]

            # move/cast labels to match logits device/dtype
            labels_ent_flat = labels_ent_flat.to(dtype=torch.long, device=logits_ent_flat.device)

            # guard against invalid targets so CE won’t crash
            valid = (labels_ent_flat >= 0) & (labels_ent_flat < C)
            labels_ent_flat = torch.where(valid, labels_ent_flat, torch.full_like(labels_ent_flat, -100))

            # compute loss (ignore -100)
            ent_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
            ent_masked_lm_loss = ent_loss_fct(logits_ent_flat, labels_ent_flat)

            # keep original convention: prepend loss to ent outputs
            ent_outputs = (ent_masked_lm_loss,) + ent_outputs









        







            # flatten
            logits_ent_flat = ent_prediction_scores.contiguous().view(-1, C)        # [B*T_ent, C]
            labels_ent_flat = ent_masked_lm_labels.contiguous().view(-1)            # [B*T_ent]

            # move + cast
            labels_ent_flat = labels_ent_flat.to(dtype=torch.long, device=logits_ent_flat.device)

            # guard against bad targets; ignore invalid ones
            valid_ent = (labels_ent_flat >= 0) & (labels_ent_flat < C)
            labels_ent_flat = torch.where(valid_ent, labels_ent_flat, torch.full_like(labels_ent_flat, -100))

            ent_loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="mean")
            ent_masked_lm_loss = ent_loss_fct(logits_ent_flat, labels_ent_flat)

            # keep the original return convention: prepend loss to entity outputs
            ent_outputs = (ent_masked_lm_loss,) + ent_outputs

        # pdb.set_trace()
        return tok_outputs, ent_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableMaskedLM(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableMaskedLM, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.cls = TableMLMHead(config)

        self.init_weights()

    def get_output_embeddings(self):
        return self.cls.tok_predictions.decoder
    
    def tie_weights(self):
        """ Make sure we are sharing the input and output embeddings.
            Export to TorchScript can't handle parameter sharing so we are cloning them instead.
        """
        tok_output_embeddings = self.get_output_embeddings()
        tok_input_embeddings = self.table.get_input_embeddings()
        if tok_output_embeddings is not None:
            self._tie_or_clone_weights(tok_output_embeddings, tok_input_embeddings)

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint)
        self.cls.load_pretrained(checkpoint)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok, input_ent_tok_length, input_ent_mask_type,
                input_ent, input_ent_type, input_ent_mask, ent_candidates,
                tok_masked_lm_labels=None, ent_masked_lm_labels=None, exclusive_ent_mask=None):
        tok_outputs, ent_outputs, ent_candidates_embeddings = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, input_ent_mask_type, input_ent, input_ent_type, input_ent_mask, ent_candidates)

        tok_sequence_output = tok_outputs[0]
        ent_sequence_output = ent_outputs[0]
        tok_prediction_scores, ent_prediction_scores = self.cls(tok_sequence_output, ent_sequence_output, ent_candidates, ent_candidates_embeddings)

        tok_outputs = (tok_prediction_scores,) + tok_outputs  # Add hidden states and attention if they are here
        ent_outputs = (ent_prediction_scores,) + ent_outputs

        # Although this may seem awkward, BertForMaskedLM supports two scenarios:
        # 1. If a tensor that contains the indices of masked labels is provided,
        #    the cross-entropy is the MLM cross-entropy that measures the likelihood
        #    of predictions for masked words.
        # 2. If `lm_labels` is provided we are in a causal scenario where we
        #    try to predict the next token for each input in the decoder.
        # pdb.set_trace()
        if tok_masked_lm_labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-1)  # -1 index = padding token
            tok_masked_lm_loss = loss_fct(tok_prediction_scores.view(-1, self.config.vocab_size), tok_masked_lm_labels.view(-1))
            tok_outputs = (tok_masked_lm_loss,) + tok_outputs
        # --------------------- ENTITY MLM LOSS (robust) --------------------
        if ent_masked_lm_labels is not None:
            # ent_prediction_scores: [B, T_ent, C]
            C = ent_prediction_scores.size(-1)  # <— define C from logits

            # flatten logits/labels
            logits_ent_flat = ent_prediction_scores.contiguous().view(-1, C)      # [B*T_ent, C]
            labels_ent_flat = ent_masked_lm_labels.contiguous().view(-1)          # [B*T_ent]

            # move/cast labels to match logits device/dtype
            labels_ent_flat = labels_ent_flat.to(dtype=torch.long, device=logits_ent_flat.device)

            # guard against invalid targets so CE won’t crash
            valid = (labels_ent_flat >= 0) & (labels_ent_flat < C)
            labels_ent_flat = torch.where(valid, labels_ent_flat, torch.full_like(labels_ent_flat, -100))

            # compute loss (ignore -100)
            ent_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
            ent_masked_lm_loss = ent_loss_fct(logits_ent_flat, labels_ent_flat)

            # keep original convention: prepend loss to ent outputs
            ent_outputs = (ent_masked_lm_loss,) + ent_outputs



        # pdb.set_trace()
        return tok_outputs, ent_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableCER(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableCER, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.cls = TableCERHead(config)

        self.loss_fct = MultiLabelSoftMarginLoss()

        self.init_weights()

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint,is_bert=False)
        self.cls.load_pretrained(checkpoint)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent, input_ent_tok, input_ent_tok_length, input_ent_type, input_ent_mask, ent_candidates,
                seed_ent=None, target_ent=None, return_tok=False):
        # pdb.set_trace()
        input_ent_mask_type = torch.zeros_like(input_ent)
        input_ent_mask_type[:,1] = 3
        tok_outputs, ent_outputs, ent_candidates_embeddings = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, input_ent_mask_type, input_ent, input_ent_type, input_ent_mask, ent_candidates)

        ent_sequence_output = ent_outputs[0]
        if ent_candidates_embeddings is not None:
            ent_prediction_scores = self.cls(ent_sequence_output[:,1,:], ent_candidates, ent_candidates_embeddings).squeeze(dim=1)

        if seed_ent is not None:
            ent_prediction_scores.scatter_add_(1, seed_ent, torch.full_like(seed_ent, -10000.0, dtype=torch.float))
        # Add hidden states and attention if they are here
        if ent_candidates_embeddings is not None:
            ent_outputs = (ent_prediction_scores,) + ent_outputs
        # pdb.set_trace()
        if target_ent is not None:
            ent_CER_loss = self.loss_fct(ent_prediction_scores, target_ent)
            ent_outputs = (ent_CER_loss,) + ent_outputs
        # pdb.set_trace()
        if return_tok:
            return tok_outputs, ent_outputs
        else:
            return ent_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableTR(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableTR, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.pooler = BertPooler(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.cls = nn.Linear(config.hidden_size, 1)

        self.loss_fct = BCEWithLogitsLoss()

        self.init_weights()

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint,is_bert=False)

    def resize_type_embedding(self):
        """ Resize the type embedding, add query type
        """
        self.config.type_vocab_size += 1
        old_embeddings = self.table.embeddings.type_embeddings
        old_num_types, old_embedding_dim = old_embeddings.weight.size()
        new_embeddings = nn.Embedding(old_num_types+1, old_embedding_dim)
        new_embeddings.to(old_embeddings.weight.device)
        # copy old embeddings back and init query type with caption type
        new_embeddings.weight.data[:old_num_types, :] = old_embeddings.weight.data
        new_embeddings.weight.data[-1, :] = old_embeddings.weight.data[0, :]
        self.table.embeddings.type_embeddings = new_embeddings

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok=None, input_ent_tok_length=None, input_ent_type=None, input_ent_mask=None,
                labels=None):
        # pdb.set_trace()
        tok_outputs, _, _ = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, None, None, input_ent_type, input_ent_mask, None)

        pooled_output = self.pooler(tok_outputs[0])
        pooled_output = self.dropout(pooled_output)
        logits = self.cls(pooled_output)
        tok_outputs = (logits,) + tok_outputs
        if labels is not None:
            TR_loss = self.loss_fct(logits.view(-1), labels.view(-1))
            tok_outputs = (TR_loss,) + tok_outputs
        # pdb.set_trace()
        return tok_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class BertTR(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(BertTR, self).__init__(config)

        self.model = BertForSequenceClassification(config)

        self.init_weights()

    def load_pretrained(self, checkpoint):
        state_dict = self.model.bert.state_dict()
        for key in state_dict:
            state_dict[key] = checkpoint['bert.'+key]
        self.model.bert.load_state_dict(state_dict)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok=None, input_ent_tok_length=None, input_ent_type=None, input_ent_mask=None,
                labels=None):
        # pdb.set_trace()
        tok_outputs = self.model(input_ids=input_tok, attention_mask=input_tok_mask, token_type_ids=input_tok_type, labels=labels)
        # pdb.set_trace()
        return tok_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableCT(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableCT, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.table.embeddings.ent_embeddings.weight.requires_grad = False
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        if config.mode in [0,3]:
            self.cls = nn.Linear(2*config.hidden_size, config.class_num, bias=True)
        else:
            self.cls = nn.Linear(config.hidden_size, config.class_num, bias=True)

        self.loss_fct = BCEWithLogitsLoss(reduction='none')
        # self.loss_fct = CrossEntropyLoss(ignore_index=-1)

        self.init_weights()

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint,is_bert=False)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok, input_ent_tok_length,
                input_ent, input_ent_type, input_ent_mask,
                column_entity_mask, column_header_mask, labels_mask, labels):
        # pdb.set_trace()
        tok_outputs, ent_outputs, ent_candidates_embeddings = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, None, input_ent, input_ent_type, input_ent_mask, None)
        if input_tok is not None:
            tok_sequence_output = self.dropout(tok_outputs[0])
            tok_col_output = torch.matmul(column_header_mask, tok_sequence_output)
            tok_col_output /= column_header_mask.sum(dim=-1,keepdim=True).clamp(1.0,9999.0)
        if input_ent_tok is not None or input_ent is not None:
            ent_sequence_output = self.dropout(ent_outputs[0])
            ent_col_output = torch.matmul(column_entity_mask, ent_sequence_output)
            ent_col_output /= column_entity_mask.sum(dim=-1,keepdim=True).clamp(1.0,9999.0)
        if input_tok is not None:
            if input_ent_tok is not None:
                logits = self.cls(torch.cat([tok_col_output, ent_col_output], dim=-1))
            else:
                logits = self.cls(tok_col_output)
        elif input_ent_tok is not None:
            logits = self.cls(ent_col_output)
        elif input_ent is not None:
            logits = self.cls(ent_col_output)
        else:
            raise Exception
        outputs = (logits,) + ent_outputs +tok_outputs
        if labels is not None:
            CT_loss = self.loss_fct(logits, labels)
            CT_loss = torch.sum(CT_loss.mean(dim=-1)*labels_mask)/labels_mask.sum()
            # CT_loss = self.loss_fct(logits.view(-1,logits.shape[-1]), (labels.argmax(-1)*labels_mask+(labels_mask-1)).long().view(-1))
            outputs = (CT_loss,) + outputs
        # pdb.set_trace()
        return outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableRE(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableRE, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.table.embeddings.ent_embeddings.weight.requires_grad = False
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        if config.mode in [0,3]:
            self.cls = nn.Linear(4*config.hidden_size, config.class_num, bias=True)
        else:
            self.cls = nn.Linear(2*config.hidden_size, config.class_num, bias=True)

        self.loss_fct = BCEWithLogitsLoss(reduction='none')

        self.init_weights()

    def load_pretrained(self, checkpoint):
        self.table.load_pretrained(checkpoint,is_bert=False)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok, input_ent_tok_length,
                input_ent, input_ent_type, input_ent_mask,
                column_entity_mask, column_header_mask, labels_mask, labels):
        # pdb.set_trace()
        tok_outputs, ent_outputs, ent_candidates_embeddings = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, None, input_ent, input_ent_type, input_ent_mask, None)
        if input_tok is not None:
            tok_sequence_output = tok_outputs[0]
            tok_col_output = torch.matmul(column_header_mask, tok_sequence_output)
            tok_col_output /= column_header_mask.sum(dim=-1,keepdim=True)
            tok_o_col_output = tok_col_output[:,1:,:]
            tok_s_col_output = tok_col_output[:,:1,:].expand_as(tok_o_col_output)
        if input_ent_tok is not None or input_ent is not None:
            ent_sequence_output = ent_outputs[0]
            ent_col_output = torch.matmul(column_entity_mask, ent_sequence_output)
            ent_col_output /= column_entity_mask.sum(dim=-1,keepdim=True)
            ent_o_col_output = ent_col_output[:,1:,:]
            ent_s_col_output = ent_col_output[:,:1,:].expand_as(ent_o_col_output)
        
        if input_tok is not None:
            if input_ent_tok is not None:
                logits = self.cls(torch.cat([tok_s_col_output, ent_s_col_output, tok_o_col_output, ent_o_col_output], dim=-1))
            else:
                logits = self.cls(torch.cat([tok_s_col_output, tok_o_col_output], dim=-1))
        elif input_ent_tok is not None:
            logits = self.cls(torch.cat([ent_s_col_output, ent_o_col_output], dim=-1))
        elif input_ent is not None:
            logits = self.cls(torch.cat([ent_s_col_output, ent_o_col_output], dim=-1))
        else:
            raise Exception
        outputs = (logits,) + ent_outputs +tok_outputs
        if labels is not None:
            RE_loss = self.loss_fct(logits, labels)
            RE_loss = torch.sum(RE_loss.mean(dim=-1)*labels_mask)/labels_mask.sum()
            outputs = (RE_loss,) + outputs
        # pdb.set_trace()
        return outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class BertRE(BertPreTrainedModel):
    def __init__(self, config):
        super(BertRE, self).__init__(config)
        self.num_labels = config.num_labels

        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, self.config.num_labels)

        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, inputs_embeds=None, labels=None):

        outputs = self.bert(input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids,
                            position_ids=position_ids,
                            head_mask=head_mask,
                            inputs_embeds=inputs_embeds)

        pooled_output = outputs[1]

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        outputs = (logits,) + outputs[2:]  # add hidden states and attention if they are here

        if labels is not None:
            loss_fct = BCEWithLogitsLoss()
            loss = loss_fct(logits.view(-1), labels.view(-1))
            # if self.num_labels == 1:
            #     #  We are doing regression
            #     loss_fct = MSELoss()
            #     loss = loss_fct(logits.view(-1), labels.view(-1))
            # else:
                # loss_fct = CrossEntropyLoss()
                # loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs

        return outputs  # (loss), logits, (hidden_states), (attentions)

class TableHeaderRanking(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(TableHeaderRanking, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.cls = TableHRHead(config)

        self.loss_fct = MultiLabelSoftMarginLoss()
        # self.loss_fct = BCEWithLogitsLoss()

        self.init_weights()

    def load_pretrained(self, checkpoint, is_bert=False):
        self.table.load_pretrained(checkpoint,is_bert=is_bert)
        self.cls.load_pretrained(checkpoint, is_bert=is_bert)

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_mask, seed_header=None, target_header=None):
        # pdb.set_trace()
        tok_outputs, _, _ = self.table(input_tok, input_tok_type, input_tok_pos, input_mask, None, None, None, None, None, None, None)

        tok_sequence_output = tok_outputs[0]
        header_prediction_scores = self.cls(tok_sequence_output[:,0,:])

        header_outputs = tok_outputs

        if seed_header is not None:
            header_prediction_scores.scatter_add_(1, seed_header, torch.full_like(seed_header, -10000.0, dtype=torch.float))
        # Add hidden states and attheaderion if they are here
        header_outputs = (header_prediction_scores,) + header_outputs
        # pdb.set_trace()
        if target_header is not None:
            header_ranking_loss = self.loss_fct(header_prediction_scores, target_header)
            header_outputs = (header_ranking_loss,) + header_outputs
        # pdb.set_trace()
        return header_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)

class HybridTableEL(BertPreTrainedModel):
    def __init__(self, config, is_simple=False):
        super(HybridTableEL, self).__init__(config)

        self.table = HybridTableModel(config, is_simple)
        self.cand_embeddings = TableELEmbeddings(config)
        self.cls = TableELHead(config)

        self.init_weights()
        self.cand_embeddings.word_embeddings = self.table.embeddings.word_embeddings

    def get_output_embeddings(self):
        return self.cls.tok_predictions.decoder
    
    def tie_weights(self):
        """ Make sure we are sharing the input and output embeddings.
            Export to TorchScript can't handle parameter sharing so we are cloning them instead.
        """
        pass

    def load_pretrained(self, checkpoint, is_bert=False):
        self.table.load_pretrained(checkpoint,is_bert=is_bert)
        self.cls.load_pretrained(checkpoint,is_bert=is_bert)
        self.cand_embeddings.word_embeddings = self.table.embeddings.word_embeddings

    def forward(self, input_tok, input_tok_type, input_tok_pos, input_tok_mask,
                input_ent_tok, input_ent_tok_length, input_ent_type, input_ent_mask,
                cand_name, cand_name_length,cand_description, cand_description_length,cand_type, cand_type_length, cand_mask,
                labels=None):
        _, ent_outputs, _ = self.table(input_tok, input_tok_type, input_tok_pos, input_tok_mask, input_ent_tok, input_ent_tok_length, None, None, input_ent_type, input_ent_mask, None)
        ent_candidates_embeddings = self.cand_embeddings(cand_name, cand_name_length,cand_description, cand_description_length,cand_type, cand_type_length)
        ent_sequence_output = ent_outputs[0][:,1:]
        ent_prediction_scores = self.cls(ent_sequence_output, ent_candidates_embeddings)

        ent_prediction_scores += (cand_mask[:,None,:]==0).float()*-10000.0
        ent_prediction_scores = ent_prediction_scores.view(-1, ent_prediction_scores.size(2))
        ent_outputs = (ent_prediction_scores,) + ent_outputs[1:]

        # Although this may seem awkward, BertForMaskedLM supports two scenarios:
        # 1. If a tensor that contains the indices of masked labels is provided,
        #    the cross-entropy is the MLM cross-entropy that measures the likelihood
        #    of predictions for masked words.
        # 2. If `lm_labels` is provided we are in a causal scenario where we
        #    try to predict the next token for each input in the decoder.
        # pdb.set_trace()
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-1)  # -1 index = padding token
            
            el_loss = loss_fct(ent_prediction_scores, labels.view(-1))
            ent_outputs = (el_loss,) + ent_outputs
        # pdb.set_trace()
        return ent_outputs  # (masked_lm_loss), (ltr_lm_loss), prediction_scores, (hidden_states), (attentions)
