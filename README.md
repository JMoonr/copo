# CoPo: Geometry-Guided Representations for Coherent Lane and Traffic Topology Reasoning in Driving Scenes

<div align="center">

[![Conference](https://img.shields.io/badge/KDD-2026-blue)](#)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-orange)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.x-red)](#)

**Official PyTorch implementation of CoPo**

[Paper](TODO)

</div>

## Introduction

CoPo is a geometry-guided framework for coherent lane and traffic topology reasoning in driving scenes. The model jointly reasons about lane centerlines, traffic elements, lane-lane topology, and lane-traffic topology on OpenLane-V2, with geometry-aware representations designed to improve relational consistency.

<p align="center">
  <img src="figs/main.jpg" width="90%" alt="CoPo framework">
</p>

## News

- **2026-05**: CoPo has been accepted to KDD 2026.

## TODO

- [ ] Add the camera-ready paper link.
- [ ] Add citation.

## Installation

This codebase follows the MMDetection3D/MMCV training style. The release was tested with Python 3.9 and CUDA 11.8. Please first install PyTorch and the OpenMMLab stack with versions compatible with your CUDA environment.

```bash
git clone https://github.com/TODO/CoPo.git
cd CoPo

conda create -n copo python=3.9 -y
conda activate copo

# PyTorch (CUDA 11.8 example)
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118

# OpenMMLab stack
pip install mmcls==0.25.0 mmcv-full==1.6.0 mmdet==2.26.0 \
  mmdet3d==1.0.0rc6 mmsegmentation==0.28.0

```

Other dependencies can be installed as needed. If your environment is based on an existing MMDetection3D installation, make sure this repository is visible in `PYTHONPATH` before running training or evaluation.

## Dataset Preparation

CoPo is evaluated on **OpenLane-V2 subset A**. Please download and prepare the dataset by following the official [OpenLane-V2 instructions](https://github.com/OpenDriveLab/OpenLane-V2/blob/master/docs/getting_started.md#download-data).

After preparing the data, update the dataset paths (`data_root` and `meta_root`) in [projects/configs/base_100x200.py](projects/configs/base_100x200.py) to point to your local OpenLane-V2 location.

## Main Experiment

The released paper configuration is:

```text
projects/configs/copo.py
```

It builds on `base_100x200.py` and enables the CoPo components used in the paper, including geometry-guided lane decoding and topology heads for lane-lane and lane-traffic reasoning.

## Training

Single-node distributed training:

```bash
bash tools/dist_train.sh \
  projects/configs/copo.py \
  4
```


## Evaluation

```bash
bash tools/dist_test.sh \
  projects/configs/copo.py \
  path/to/checkpoint.pth \
  4 \
  --eval
```

## Repository Structure

```text
projects/
├── configs/                      # CoPo config (base_100x200.py + copo.py)
├── topodv/                       # CoPo model, BEV encoder, lane decoder, topology heads
└── topomlp/                      # Dataset, heads, and utilities adapted for OpenLane-V2 topology reasoning
tools/                            # MMDetection-style training/evaluation scripts
figs/                             # Figures used by the README and paper assets
```

## Acknowledgement

This repository builds on the MMDetection3D ecosystem and OpenLane-V2 tooling. We thank the authors and maintainers of OpenLane-V2, TopoMLP, BEVFormer, DETR/Deformable DETR, PETR, MMCV, MMDetection, and MMDetection3D for their excellent open-source work.


## License

This project is released under the Apache-2.0 License. See [LICENSE](LICENSE) for details. Dataset files, pretrained weights, and third-party code follow their original licenses.
