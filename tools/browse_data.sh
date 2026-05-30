#!/bin/bash


export PYTHONPATH="$(dirname $0)/..":$PYTHONPATH

cfg=projects/configs/topodv2/dv2_ep15_q300_lctepemb_lctepos_count-te-num.py

CUDA_VISIBLE_DEVICES='0' PORT=12027 python tools/misc/browse_dataset.py $cfg --output-dir work_dirs/count
