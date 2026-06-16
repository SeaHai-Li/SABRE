import torch
import torch.nn as nn
from transformers import AutoModel


class RelationFocalLoss(nn.Module):
    """
    Focal loss for the sparse relation matrix in metaphorical relation extraction.
    """
    def __init__(self, alpha=0.75, gamma=2.0, pos_weight=15.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float))

    def forward(self, logits, labels, mask=None):
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels.float(),
            reduction="none",
            pos_weight=self.pos_weight.to(logits.device),
        )
        pt = torch.exp(-loss)
        loss = self.alpha * (1 - pt) ** self.gamma * loss

        if mask is not None:
            loss = loss * mask
            return loss.sum() / (mask.sum() + 1e-9)
        return loss.mean()


class Biaffine(nn.Module):
    """
    Biaffine scorer for directed Source -> Target span pairs.

    The head and tail projections are kept separate so that score(i, j) is not
    forced to be the same as score(j, i).
    """
    def __init__(self, in_size, out_size, bias_x=True, bias_y=True):
        super().__init__()
        self.bias_x = bias_x
        self.bias_y = bias_y
        self.U = nn.Parameter(torch.Tensor(in_size + int(bias_x), out_size, in_size + int(bias_y)))
        nn.init.xavier_normal_(self.U)

    def forward(self, x, y):
        # x, y: (batch, num_spans, hidden)
        if self.bias_x:
            x = torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)
        if self.bias_y:
            y = torch.cat((y, torch.ones_like(y[..., :1])), dim=-1)

        # Head(x) @ U @ Tail(y)^T
        bilinear = torch.einsum("bxi,ioj->bxoj", x, self.U)
        return torch.einsum("bxoj,byj->bxyo", bilinear, y)


class SABRE(nn.Module):
    """
    Semantic Anchored Biaffine Relation Extractor.

    The input ids should already contain the label-augmented sequence described
    in the paper: [CLS] semantic anchors [SEP] sentence [SEP].
    """
    def __init__(self, model_name="hfl/chinese-bert-wwm-ext", hidden_size=None, dropout_prob=0.1, max_span_width=15):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, use_safetensors=False)

        if hidden_size is None:
            hidden_size = self.encoder.config.hidden_size

        # Span representation in Eq. (3): start boundary, end boundary, width.
        self.width_dim = 20
        self.width_embedding = nn.Embedding(max_span_width + 1, self.width_dim)
        self.span_rep_dim = hidden_size * 2 + self.width_dim

        self.span_start_proj = nn.Linear(hidden_size, hidden_size)
        self.span_end_proj = nn.Linear(hidden_size, hidden_size)
        self.span_layer_norm = nn.LayerNorm(self.span_rep_dim)
        self.dropout = nn.Dropout(dropout_prob)

        # 0: None, 1: Tenor, 2: Vehicle, 3: Vehicle Action,
        # 4: Vehicle Attribute, 5: Vehicle Part.
        self.entity_classifier = nn.Linear(self.span_rep_dim, 6)

        # Biaffine decoder in Eq. (4)-(5).
        self.rel_head_proj = nn.Linear(self.span_rep_dim, hidden_size)
        self.rel_tail_proj = nn.Linear(self.span_rep_dim, hidden_size)
        self.biaffine = Biaffine(hidden_size, 1)

        self.rel_loss_fn = RelationFocalLoss()
        weights = torch.tensor([0.4, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.register_buffer("entity_weights", weights)
        self.ent_loss_fn = nn.CrossEntropyLoss(weight=self.entity_weights, ignore_index=-100)

    def get_span_reps(self, sequence_output, starts, ends):
        batch_size, num_spans = starts.shape
        batch_idx = torch.arange(batch_size, device=starts.device).unsqueeze(1).expand(batch_size, num_spans)

        h_start = self.span_start_proj(sequence_output[batch_idx, starts])
        h_end = self.span_end_proj(sequence_output[batch_idx, ends])

        widths = (ends - starts + 1).clamp(0, self.width_embedding.num_embeddings - 1)
        h_width = self.width_embedding(widths)

        span_reps = torch.cat([h_start, h_end, h_width], dim=-1)
        return self.dropout(self.span_layer_norm(span_reps))

    def forward(self, input_ids, attention_mask, span_idx, rel_labels=None, entity_labels=None):
        sequence_output = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
        span_reps = self.get_span_reps(sequence_output, span_idx[:, :, 0], span_idx[:, :, 1])

        ent_logits = self.entity_classifier(span_reps)

        rel_h = self.rel_head_proj(span_reps)
        rel_t = self.rel_tail_proj(span_reps)
        rel_logits = self.biaffine(rel_h, rel_t).squeeze(-1)

        total_loss = None
        if rel_labels is not None and entity_labels is not None:
            loss_e = self.ent_loss_fn(ent_logits.reshape(-1, 6), entity_labels.reshape(-1))

            valid_mask = (entity_labels != -100).float()
            rel_mask = valid_mask.unsqueeze(2) * valid_mask.unsqueeze(1)
            loss_r = self.rel_loss_fn(rel_logits, rel_labels, mask=rel_mask)

            total_loss = loss_e + loss_r

        return total_loss, rel_logits, ent_logits
