from sentence_transformers import SentenceTransformer
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
import torch
import torch.nn as nn
import openai
import numpy as np


class RobertaTopicModelling(nn.Module):

  def __init__(self,
               base_model_name: str = "roberta-base",
               external_dim: int = 1536,
               d_model: int = 768,
               use_embed_layernorm_and_dropout: bool = True):

    super().__init__()
    self.roberta = RobertaModel.from_pretrained(
        base_model_name,
        add_pooling_layer=False,
        output_hidden_states=False,
        output_attentions=False
        )

    self.config: RobertaConfig = self.roberta.config
    self.hidden_size = d_model

    if self.hidden_size != self.config.hidden_size:
      raise ValueError(
          f"d_model={self.hidden_size} but RoBERTa expects hidden_size={self.config.hidden_size}. Load a matching RoBERTa or set d_model= None."
      )

    # projection from external (e.g., openai text-embedding-3-large) embedding into model hidden space
    self.proj = nn.Linear(external_dim, self.hidden_size, bias = True)
    # freezes word embeddings. Toggle to switch it to TRUE
    self.roberta.embeddings.word_embeddings.weight.requires_grad = False

    self.use_embed_ln_do = use_embed_layernorm_and_dropout
    if self.use_embed_ln_do:
      self.embed_ln = self.roberta.embeddings.LayerNorm
      self.embed_dropout = self.roberta.embeddings.dropout


  def _word_embed(self, input_ids: torch.Tensor) -> torch.Tensor:

    # token embeddings only ( non trainable )
    x =  self.roberta.embeddings.word_embeddings(input_ids)
    if self.use_embed_ln_do:
      x = self.embed_ln(x)
      x = self.embed_dropout(x)

    return x

  def forward(self,
              input_ids: torch.Tensor,
              attention_mask: torch.Tensor,
              external_embedding: torch.Tensor):

    """
    Args:
      input_ids:            (B, K)
      attention_mask:       (B, K) with 1 for real tokens, 0 for padding
      external_embedding:   (B, external_dim) - e.g., from openai text-embedding-3-large (tensor on same device)

    Returns:
      last_hidden_states: (B, K, H) and control_vec: (B, H)
    """

    device = input_ids.device
    hidden_states = self._word_embed(input_ids)
    control_vec = self.proj(external_embedding)

    for layer in self.roberta.encoder.layer:

      B, K, H = hidden_states.shape

      # append control token -> (B, K + 1, H)
      ctrl = control_vec.unsqueeze(1)
      hs_aug = torch.cat([hidden_states, ctrl], dim = 1)

      # build augmented mask (control attends to/ visible by all)
      ctrl_mask = torch.ones(B, 1, device=device, dtype=attention_mask.dtype)
      attn_mask_aug = torch.cat([attention_mask, ctrl_mask], dim=1)   # (B, K + 1)
      extended_mask_aug = self.roberta.get_extended_attention_mask(
          attn_mask_aug, attn_mask_aug.shape, device
      )

      # one transformer block over k + 1 tokens
      outputs = layer(
          hs_aug,
          attention_mask = extended_mask_aug,
          output_attentions = False
      )

      hs_aug = outputs[0] # (B, K + 1, H)
      hidden_states = hs_aug[:, :K, :]

    return hidden_states, control_vec     # we are comparing with the control vector now , not the representation after the self attention


class Head(nn.Module):

  """
  Dynamic classifier head ~ Scores each token by dotting its hidden state with a projected  Vector.
  Produces logits (pre-softmax) of shape (B, K).
  """

  def __init__(self, scale_like_attention = True):
    super().__init__()
    self.scale_like_attention = scale_like_attention

  def forward(self, last_hidden_state, control_vec):
    """
    last_hidden_state: (B, K, H)
    control_vec:       (B, H)     <- from encoder
    returns logits:    (B, K)
    """
    logits = torch.einsum('bkd, bd->bk', last_hidden_state, control_vec)        # (B, K)
    if self.scale_like_attention:
      logits = logits * (last_hidden_state.size(-1) ** -0.5)
    return logits



def masked_log_softmax(logits, attention_mask)