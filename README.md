## Overview
This repository implements a cliff-aware scoring model for virtual screening based on molecular pair representations. The model learns to identify activity cliffs between structurally similar molecules and uses the resulting cliff score as a selection signal. By prioritizing molecules likely to induce activity cliffs, the method focuses on informative and high-impact candidates. This approach provides a simple yet effective alternative to uncertainty-based active learning in hit discovery. This repository is built on top of the implementation in [1] (https://github.com/biomed-AI/GLARE) and extends it with a cliff-aware scoring module.

## Environment

Required dependencies and versions:

* Python 3.9
* Torch 1.13.1
* Torch Geometric 2.4.0
* Rdkit 2023.3.2
``` bash
conda env create -f environment.yml
conda activate ACActive
```

## Data

Run `python utils/preprocess_data.py` to preprocess LIT-PCBA.

Run `python utils/preprocess_data_enamine.py` to preprocess Enamine.

## Training

For LIT-PCBA, run this command:

``` bash
python main.py -cuda $cuda -output_folder "result/VDR" -mode "a" -architecture "ginl" -strategy "cliff" -dataset "VDR" -seed 0 -start_active_num 1 -start_num 64 -batch_size 64 -max_screen_size 1000 -ensemble_size 10 -epochs 50
```

For Enamine, run this command:

``` bash
python main.py -cuda $cuda -output_folder "result/Enamine50k" -mode "a" -architecture "gine" -strategy "grpo" -dataset "EnamineHTS" -seed 0 -start_active_num 1 -start_num 2100 -batch_size 2100 -max_screen_size 12600 -ensemble_size 10 -epochs 3
```

## Docker
### preprocess data
``` bash
docker run -it -v ./data:/workspace/data -w /workspace/utils <docker_img> python ./preprocess_data.py
docker run -it -v ./data:/workspace/data -w /workspace/utils <docker_img> python ./preprocess_data_enamine.py
```
### Training
For LIT-PCBA, run this command:

``` bash
docker run -it --gpus all -v .:/workspace <docker_img> python main.py -cuda 0 -output_folder "result/ALDH1" -mode "a" -architecture "ginl" -strategy "cliff" -dataset "ALDH1" -seed 0 -start_active_num 1 -start_num 64 -batch_size 64 -max_screen_size 1000 -ensemble_size 10 -epochs 50
```

For Enamine, run this command:

``` bash
docker run -it --gpus all -v .:/workspace <docker_img> python main.py -cuda 0 -output_folder "result/ALDH1" -mode "a" -architecture "gine" -strategy "cliff" -dataset "EnamineHTS" -seed 0 -start_active_num 1 -start_num 2100 -batch_size 2100 -max_screen_size 12600 -ensemble_size 10 -epochs 3
```

## Reference
```
@inproceedings{
    chen2025reinforced,
    title={Reinforced Active Learning for Large-Scale Virtual Screening with Learnable Policy Model},
    author={Yicong Chen and Jiahua Rao and Jiancong Xie and Dahao Xu and Zhen WANG and Yuedong Yang},
    booktitle={Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025},
    url={https://neurips.cc/virtual/2025/poster/119971}
}
```

