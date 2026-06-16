<h1 align="center">SABRE</h1>

<p align="center">
  <b>Semantic Anchored Biaffine Relation Extraction for Chinese Metaphors</b>
</p>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/IJCNN-2026-blue" alt="IJCNN 2026"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-green" alt="GPL-3.0 License"></a>
  <a href="#"><img src="https://img.shields.io/badge/python-3.9%2B-yellow" alt="Python 3.9+"></a>
</p>

<p align="center">
  <img src="img/framework.png" width="900" alt="SABRE framework">
</p>

## Introduction

SABRE is a one-stage framework for Chinese Metaphorical Relation Extraction
(MRE). It constructs label-augmented inputs with semantic anchors, represents
candidate spans with boundary and width features, and applies a biaffine decoder
to model directed Source-to-Target metaphorical relations.

The central motivation is to reduce the recall bottleneck caused by cascaded
"generate-then-classify" decoding, while explicitly modeling the asymmetric
structure of metaphorical mappings.

## Main Results

The results are reported on the CMRE benchmark with Chinese-BERT-WWM-ext.

| Model | Relation P | Relation R | Relation F1 | Span F1 |
| --- | ---: | ---: | ---: | ---: |
| SpERT-based baseline | 70.71 | 57.59 | 63.46 | 71.64 |
| SABRE | 66.85 | 67.22 | **67.04** | **75.65** |

SABRE improves Relation F1 by **3.58** points and Relation Recall by **9.63**
points over the SpERT-based CMRE baseline.

## Dataset and Baseline

SABRE is evaluated on the CMRE benchmark. The dataset format and the baseline
comparison follow the public CMRE repository:
[cnunlp/CMRE](https://github.com/cnunlp/CMRE).

This repository does not redistribute the dataset. Please follow the original
CMRE repository for dataset access and usage terms.

## Repository Structure

```text
SABRE/
├── img/
│   └── framework.png
├── data.py          # CMRE reader and Semantic Anchor input construction
├── model.py         # SABRE model
├── train.py         # training script
├── requirements.txt
├── LICENSE
└── README.md
```

This repository includes training code and data preprocessing code. It does not
include datasets, checkpoints, evaluation scripts, experiment logs, or paper
submission files.

## Installation

```bash
pip install -r requirements.txt
```

## Training

Prepare a CMRE-style jsonlines training file and run:

```bash
python train.py \
  --train_file path/to/train_data.jsonlines \
  --output_dir checkpoints \
  --prompt_type cn_detailed \
  --batch_size 64 \
  --epochs 50
```

Supported prompt settings:

| Argument | Description |
| --- | --- |
| `cn_detailed` | detailed Chinese semantic anchors |
| `cn_simple` | short Chinese labels |
| `en` | English label prompts |
| `no` | non-semantic tags for ablation |

## Citation

```bibtex
@inproceedings{liu2026sabre,
  title     = {SABRE: Semantic Anchored Biaffine Relation Extraction for Chinese Metaphors},
  author    = {Liu, Mingchao and Wang, Shuo},
  booktitle = {Proceedings of the International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026}
}
```

## License

This project is released under the GNU General Public License v3.0.
