import json
import random

import torch
from torch.utils.data import Dataset


ENTITY_LABEL_TO_ID = {
    "无关片段": 0,
    "本体": 1,
    "喻体": 2,
    "喻体动作": 3,
    "喻体属性": 4,
    "喻体部件": 5,
}


class CMREDataset(Dataset):
    """
    Reader for CMRE-style jsonlines data.

    The expected data fields follow the public cnunlp/CMRE repository format.
    Each sample is normalized into tokens, candidate spans, and directed
    metaphorical relations.
    """
    def __init__(self, data_path):
        self.data = []
        self.label_map = {
            "None": "无关片段",
            "无关片段": "无关片段",
            "本体": "本体",
            "喻体": "喻体",
            "喻体动作": "喻体动作",
            "喻体属性": "喻体属性",
            "喻体部件": "喻体部件",
        }
        self._load_data(data_path)

    def _load_data(self, path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                tokens = [token for sent in row["sentences"] for token in sent]

                spans = []
                span_pos_to_idx = {}
                for pos, label in row["spans_type"]:
                    label = self.label_map.get(label)
                    if label is None:
                        continue

                    spans.append({
                        "word_start_idx": pos[0],
                        "word_end_idx": pos[1],
                        "label": label,
                    })
                    span_pos_to_idx[tuple(pos)] = len(spans) - 1

                relations = []
                for cluster in row["clusters"]:
                    if len(cluster) < 2:
                        continue
                    head_pos, tail_pos = tuple(cluster[0]), tuple(cluster[1])
                    if head_pos in span_pos_to_idx and tail_pos in span_pos_to_idx:
                        relations.append({
                            "head": span_pos_to_idx[head_pos],
                            "tail": span_pos_to_idx[tail_pos],
                            "label": "隐喻关系",
                        })

                self.data.append({"tokens": tokens, "spans": spans, "relations": relations})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def get_semantic_anchors(prompt_type="cn_detailed"):
    """
    Semantic anchors used in the label-augmented input layer of SABRE.
    """
    if prompt_type == "en":
        return [
            "none entity",
            "metaphor target",
            "metaphor source",
            "metaphorical action",
            "metaphorical attribute",
            "metaphorical part",
        ]

    if prompt_type == "no":
        return ["[TAG0]", "[TAG1]", "[TAG2]", "[TAG3]", "[TAG4]", "[TAG5]"]

    if prompt_type == "cn_simple":
        return ["无关片段", "本体", "喻体", "喻体动作", "喻体属性", "喻体部件"]

    return [
        "无关片段：句子中不参与隐喻构建的普通实体或字面义词语。",
        "本体：隐喻关系中被描述、被比喻的实际主体对象。例如“车在喝油”中的“车”。",
        "喻体：隐喻关系中用来比喻或描述本体的词语。例如“车在喝油”中的“油”。",
        "喻体动作：源自喻体范畴，但被用来描述本体行为的动词。例如“车在喝油”中的“喝”。",
        "喻体属性：源自喻体范畴，用来修饰本体的形容词或状态特征。例如形容柳树“温柔”。",
        "喻体部件：作为隐喻源头的组成部分或器官，映射到本体上。例如“工业的心脏”中的“心脏”。",
    ]


def sabre_collate_fn(batch, tokenizer, device, max_len=512, neg_ratio=4.0, prompt_type="cn_detailed"):
    """
    Build SABRE training tensors.

    This function implements the paper's label-augmented input:
    [CLS] semantic anchors [SEP] sentence tokens [SEP].
    """
    anchor_tokens = [tokenizer.cls_token]
    for label in get_semantic_anchors(prompt_type):
        anchor_tokens.extend(tokenizer.tokenize(label))
        anchor_tokens.append(tokenizer.sep_token)

    anchor_ids = tokenizer.convert_tokens_to_ids(anchor_tokens)
    text_start_offset = len(anchor_ids)

    batch_input_ids, batch_attention_mask = [], []
    batch_span_idx, batch_rel_labels, batch_entity_labels = [], [], []

    for item in batch:
        text_enc = tokenizer(
            item["tokens"],
            is_split_into_words=True,
            add_special_tokens=False,
            truncation=True,
            max_length=max_len - text_start_offset - 1,
        )

        input_ids = anchor_ids + text_enc["input_ids"] + [tokenizer.sep_token_id]
        attention_mask = [1] * len(input_ids)

        pad_len = max_len - len(input_ids)
        if pad_len > 0:
            input_ids += [tokenizer.pad_token_id] * pad_len
            attention_mask += [0] * pad_len

        word_ids = text_enc.word_ids()
        token_spans, span_labels, valid_idx = [], [], []
        pos_span_set = set()

        for i, span in enumerate(item["spans"]):
            w_start = span["word_start_idx"]
            w_end = span["word_end_idx"]
            pos_span_set.add((w_start, w_end))

            aligned = align_word_span(word_ids, w_start, w_end)
            if aligned is None:
                continue

            t_start, t_end = aligned
            token_spans.append([t_start + text_start_offset, t_end + text_start_offset])
            span_labels.append(ENTITY_LABEL_TO_ID.get(span["label"], 0))
            valid_idx.append(i)

        sample_negative_spans(
            token_spans,
            span_labels,
            pos_span_set,
            word_ids,
            text_start_offset,
            len(item["tokens"]),
            int(len(token_spans) * neg_ratio) + 2,
        )

        if not token_spans:
            token_spans.append([0, 0])
            span_labels.append(-100)
            rel_mat = torch.zeros((1, 1))
        else:
            rel_mat = torch.zeros((len(token_spans), len(token_spans)))
            old_to_new = {old: new for new, old in enumerate(valid_idx)}
            for rel in item["relations"]:
                if rel["head"] in old_to_new and rel["tail"] in old_to_new:
                    rel_mat[old_to_new[rel["head"]], old_to_new[rel["tail"]]] = 1.0

        batch_input_ids.append(torch.tensor(input_ids))
        batch_attention_mask.append(torch.tensor(attention_mask))
        batch_span_idx.append(torch.tensor(token_spans))
        batch_rel_labels.append(rel_mat)
        batch_entity_labels.append(torch.tensor(span_labels))

    return pad_batch(
        batch_input_ids,
        batch_attention_mask,
        batch_span_idx,
        batch_rel_labels,
        batch_entity_labels,
        device,
    )


def align_word_span(word_ids, word_start, word_end):
    token_start, token_end = -1, -1

    try:
        token_start = word_ids.index(word_start)
    except ValueError:
        return None

    for idx in range(len(word_ids) - 1, -1, -1):
        if word_ids[idx] == word_end:
            token_end = idx
            break

    if token_start == -1 or token_end == -1:
        return None
    return token_start, token_end


def sample_negative_spans(token_spans, span_labels, pos_span_set, word_ids, text_start_offset, doc_len, target_neg):
    attempts, added = 0, 0
    sampled = set()

    while added < target_neg and attempts < 100:
        attempts += 1
        start = random.randint(0, max(0, doc_len - 1))
        length = random.choices([1, 2, 3, 4, 5, 6], weights=[0.1, 0.3, 0.3, 0.2, 0.05, 0.05])[0]
        end = min(doc_len - 1, start + length - 1)

        if (start, end) in pos_span_set or (start, end) in sampled:
            continue

        aligned = align_word_span(word_ids, start, end)
        if aligned is None:
            continue

        token_start, token_end = aligned
        token_spans.append([token_start + text_start_offset, token_end + text_start_offset])
        span_labels.append(0)
        sampled.add((start, end))
        added += 1


def pad_batch(input_ids, attention_mask, span_idx, rel_labels, entity_labels, device):
    max_spans = max(s.size(0) for s in span_idx)
    padded_spans, padded_rels, padded_entities = [], [], []

    for spans, rels, labels in zip(span_idx, rel_labels, entity_labels):
        n = spans.size(0)
        padded_spans.append(torch.cat([spans, torch.zeros(max_spans - n, 2, dtype=torch.long)], dim=0))

        rel_new = torch.zeros((max_spans, max_spans))
        rel_new[:n, :n] = rels
        padded_rels.append(rel_new)

        padded_entities.append(torch.cat([labels, torch.full((max_spans - n,), -100, dtype=torch.long)], dim=0))

    return {
        "input_ids": torch.stack(input_ids).to(device),
        "attention_mask": torch.stack(attention_mask).to(device),
        "span_idx": torch.stack(padded_spans).to(device),
        "rel_labels": torch.stack(padded_rels).to(device),
        "entity_labels": torch.stack(padded_entities).to(device),
    }

