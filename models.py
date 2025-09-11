from sentence_transformers import SentenceTransformer
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import torch
import torch.nn as nn
import numpy as np
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm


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

    return hidden_states, control_vec     # we are comparing with the control vector now , not the representation after the self 
  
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

def masked_log_softmax(logits, attention_mask):
  """
  logits:         (B, K)
  attention_mask: (B, K) with 1 for real tokens, 0 for pads
  returns log_probs: (B, K) where pads have ~-inf and zero gradient mass
  """

  # add a huge negative to padded positions, then log_softmax over tokens
  very_neg = -1e9
  attention_mask = attention_mask.to(dtype=logits.dtype)
  masked_logits = logits + (1 - attention_mask) * very_neg
  log_probs = nn.functional.log_softmax(masked_logits, dim=1)
  return log_probs

def count_argmax_mismatches(log_probs, target_dist, attention_mask):

  """
  returns  the number of rows where the argmax(log_probs) != argmax(target_dist),
  considering only valid (non-pad) positions per attention_mask

  log_probs:      (B, K)
  target_dist:    (B, K)
  attention_mask: (B, K) with 1 for real tokens, 0 for pads
  """

  very_neg = -1e9
  masked_log_probs = log_probs + (1 - attention_mask) * very_neg
  pred_idx = masked_log_probs.argmax(dim=1)
  target_idx = target_dist.argmax(dim=1)

  # number of mismatches
  return (pred_idx != target_idx).sum().item()


def dist_ce_loss(log_probs, target_dist, attention_mask, eps=1e-12):
  """
  Cross entropy with soft targets over valid tokens only:
    L = -sum_j y_j * log p_j/y_j
  target_dist will be renormalized over non-pad tokens to sum to 1.
  """

  # Similar to KL divergence but differ by a vector
  attention_mask = attention_mask.to(dtype=log_probs.dtype)
  y = target_dist * attention_mask
  y = y / (y.sum(dim=1, keepdim=True).clamp_min(eps))              # (B, K)
  loss = -(y * log_probs).sum(dim=1)                               # (B, )
  return loss.mean()

class TwinEncoder:

  def __init__(self):
    self.encoder = RobertaTopicModelling()
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    # Scoring Attention Head
    self.head = Head()
    self.rob_tokenizer = RobertaTokenizer.from_pretrained("roberta-base", use_fast=True)

    # Optimiser over ALL trainable params (encoder + head)
    self.params = [p for p in list(self.encoder.parameters()) + list(self.head.parameters()) if p.requires_grad]
    self.optim = torch.optim.AdamW(self.params, lr=2e-5, weight_decay=0.01)


  def train_step(self, batch):
    input_ids, attention_mask, openai_embedding, target_dist = batch
    self.encoder.train()
    self.head.train()

    H, control_vec = self.encoder(input_ids=input_ids,
                attention_mask=attention_mask,
                external_embedding=openai_embedding)        # (B, K, D)
    logits = self.head(H, control_vec)                           # (B, K)
    log_probs = masked_log_softmax(logits, attention_mask)  # (B, K)

    loss = dist_ce_loss(log_probs, target_dist, attention_mask)
    mismatch = count_argmax_mismatches(log_probs, target_dist, attention_mask)
    loss.backward()
    self.optim.step()
    self.optim.zero_grad()
    return( loss.item(), mismatch)

  def test_model(self, test_loader):
    """
    Evaluate on the sampled_shuffled test_dataset wrapped by a Data Loader.
    Returns: count of mismatches
    """

    encoder_training = self.encoder.training
    head_training = self.head.training
    self.encoder.eval()
    self.head.eval()

    mismatch_count = 0
    with torch.no_grad():
      for batch in test_loader:
        input_ids, attention_mask, openai_embedding, target_dist = batch

        H, control_vec = self.encoder(input_ids=input_ids,
                attention_mask=attention_mask,
                external_embedding=openai_embedding)
        logits = self.head(H, control_vec)
        log_probs = masked_log_softmax(logits, attention_mask)
        mismatch = count_argmax_mismatches(log_probs, target_dist, attention_mask)
        mismatch_count += mismatch

    self.encoder.train(encoder_training)
    self.head.train(head_training)
    return mismatch_count
  
  def collate(self, batch):

    texts, labels,  list_topics, list_one_hot, list_openai_embeddings = zip(*batch)
    # Generate a list of token IDs for each topic in each list of topics
    # Since positional embeddings are disabled, 512 tokens restriction doesnt matter anymore
    list_ids = [torch.tensor([self.rob_tokenizer.convert_tokens_to_ids(self.rob_tokenizer.tokenize(topic, add_prefix_space=True))[0] for topic in topics], dtype=torch.long) for topics in list_topics]
    list_one_hot_tensors = [torch.tensor(x, dtype=torch.float32) for x in list_one_hot]

    pad_id = self.rob_tokenizer.pad_token_id
    input_ids = pad_sequence(list_ids, batch_first=True, padding_value=pad_id)                                          # input_ids      ~ B, Kmax
    one_hot_labels = pad_sequence(list_one_hot_tensors, batch_first=True, padding_value=0)                              # one_hot_labels ~ B, Kmax
    attention_mask = (input_ids != pad_id).long()                                                                       # attention_mask ~ B, Kmax

    # with torch.no_grad(), used if the embedding mdoel id hugging face not api call like openai to prevent wasteful graph computation.
    openai_external_embeddings = torch.tensor(list_openai_embeddings, dtype=torch.float32)

    return (    input_ids.to(self.device),
          attention_mask.to(self.device),
          openai_external_embeddings.to(self.device),
          one_hot_labels.to(self.device)
     )


class PDFDataset(Dataset):
  def __init__(self, df):
    self.df = df

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    text = row['text']
    label = row['label']
    topics = row['topics']
    one_hot = row['one_hot']
    external_embedding = row['external_embedding']
    return text, label, topics, one_hot, external_embedding

