<p align="center">
  <a href="https://github.com/LMDHQ-0420/BatteryBench"><img src="asset/logo.svg" alt="BatteryBench logo" width="520"></a>
</p>

<h1 align="center">BatteryBench</h1>

<p align="center"><strong>A unified benchmark for battery lifetime and state-of-health prediction across chemistries and generalization levels.</strong></p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.12.0" src="https://img.shields.io/badge/PyTorch-2.12.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <img alt="CUDA 12.6" src="https://img.shields.io/badge/CUDA-12.6-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square"></a>
  <img alt="1,350 completed experiments" src="https://img.shields.io/badge/Experiments-1%2C350-8A2BE2?style=flat-square">
  <a href="https://github.com/LMDHQ-0420/BatteryBench/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/LMDHQ-0420/BatteryBench?style=flat-square&logo=github"></a>
</p>

<p align="center">🔋 Multi-chemistry &nbsp;·&nbsp; 📈 SOH & RUL &nbsp;·&nbsp; 🧭 Four-Level generalization</p>

<p align="center"><a href="README-ZH.md">中文</a> · <a href="#raw-datasets">Raw datasets</a> · <a href="#input-protocol">Input protocol</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a></p>

## About

BatteryBench provides a shared training and evaluation interface for battery lifetime and state-of-health prediction. It covers Li-ion, CALB, Na-ion, and Zn-ion experiments, together with a Four-Level protocol for same-dataset cross-batch (L1), cross-dataset (L2), cross-cathode (L3), and cross-ion (L4) generalization.

All tasks use the complete positive-current charge segment, with each curve linearly resampled to 400 points. Voltage is divided by the maximum voltage of that charge segment, while current and charge capacity are divided by nominal cell capacity. Discharge capacity provides the SOH, EOL, and RUL labels.

### Raw Datasets

The dataset names below link directly to their raw-data sources. Please follow each source license and cite the corresponding dataset publication.

**[CALB](https://zenodo.org/records/17960956)** · **[CALCE](https://calce.umd.edu/battery-data)** · **[HNEI](https://www.batteryarchive.org/index.html)** · **[HUST](https://data.mendeley.com/datasets/nsc7hnsg4s/2)** · **[ISU-ILCC](https://iastate.figshare.com/articles/dataset/_b_ISU-ILCC_Battery_Aging_Dataset_b_/22582234)** · **[MATR](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204)** · **[MICH](https://www.batteryarchive.org/index.html)** · **[MICH-EXP](https://www.batteryarchive.org/index.html)** · **[RWTH](https://publications.rwth-aachen.de/record/818642/files/Rawdata.zip)** · **[SDU](https://zenodo.org/records/14859405)** · **[SNL](https://www.batteryarchive.org/index.html)** · **[Stanford](https://data.matr.io/8/)** · **[Tongji](https://zenodo.org/records/6405084)** · **[UL-PUR](https://www.batteryarchive.org/index.html)** · **[XJTU](https://zenodo.org/records/10963339)** · **[Na-ion](https://zenodo.org/records/17960956)** · **[Zn-ion](https://zenodo.org/records/17960956)**

External evaluation only: **[CMU eVTOL](https://doi.org/10.1184/R1/14226830)** · **[HYDRA](https://doi.org/10.5281/zenodo.13318553)**

## Input Protocol

| Task | Observed input | Tensor shape | Channels | Target |
|---|---|---|---|---|
| SOH Point | Complete charge curve of the current cycle | <code>[B, 1, 2, 400]</code> | V, I | Current-cycle SOH |
| SOH Trajectory | Complete charge curves from cycle 1 through cycle u | <code>[B, S, 3, 400]</code> | V, I, Q<sub>charge</sub> | SOH from cycle u+1 to EOL |
| RUL | Complete charge curves from cycle 1 through cycle u | <code>[B, S, 3, 400]</code> | V, I, Q<sub>charge</sub> | Battery lifetime/EOL |

Unobserved history positions are zero-filled and masked through <code>curve_attn_mask</code>. SOH trajectory loss and metrics are computed after the last observed cycle.

## Data Splits

Splits are defined at the **battery level**, with all cycles from a battery assigned to the same split. A fixed <code>split_seed: 1</code> defines the train, validation, and test batteries shared by training seeds 1–5. The training seed controls model initialization and optimization.

| Domain | Training | Validation | Test | Split rule |
|---|---|---|---|---|
| Li-ion | 70% | 10% | 20% | Fixed battery-level random split |
| CALB | 60% | 20% | 20% | Fixed battery-level random split |
| Na-ion | 60% | 20% | 20% | Fixed battery-level random split |
| Zn-ion | 60% | 20% | 20% | Fixed battery-level random split |

The **Four-Level** split measures different forms of generalization as the test distribution moves away from the training pool. Its training pool contains HUST batches 1–7 and 10, MATR batches 1–3, RWTH, SDU, Stanford, Tongji, ISU-ILCC, MICH, CALB, and XJTU. Eight percent of each cathode group is used for validation, and the datasets below form the fixed test sets.

| Level | Generalization setting | Fixed test set |
|---|---|---|
| L1 | Same chemistry and dataset, unseen batches | HUST batches 8–9 |
| L2 | Same chemistry under an unseen batch/protocol distribution | MATR batch 4 |
| L3 | Unseen Li-ion cathode and dataset distributions | CALCE and HNEI |
| L4 | Unseen ion chemistry | Na-ion and Zn-ion |

## Models

| Family | Models |
|---|---|
| MLP / linear | MLP, DLinear |
| Recurrent | GRU, BiGRU, LSTM, BiLSTM |
| Convolutional | CNN, MICN |
| Transformer / mixer | Transformer, PatchTST, Autoformer, iTransformer, TimeMixer |
| Battery-specific | BatLiNet, [CNN-ASTLSTM](https://doi.org/10.1016/j.rser.2021.111843) (charge-curve adaptation), [HCNN](https://doi.org/10.1016/j.apenergy.2021.116897) (V/I adaptation), IC2ML, Severson |

CNN-ASTLSTM encodes charge curves with a CNN and active-state-tracking LSTM cells. HCNN combines charge-curve differences, 3D/2D convolutions, charging-feature attention, and multiscale cycle attention. Both use BatteryBench charge V/I inputs, with historical cycles for trajectory and RUL prediction. Original implementations: [CNN-ASTLSTM](https://github.com/Lipenghua-CQ/CNN-ASTLSTM) and [HCNN](https://data.mendeley.com/datasets/ms2f63ng3y/1).

## Results

Across four datasets and the Four-Level split, we report three tasks, 18 models, and five training seeds: 1,350 complete experiments. Values are **mean ± population standard deviation** over five seeds. Bold marks the lowest mean in each metric column. Each table runs from fewer best-in-column results at the top to more at the bottom; ties are ranked by average position across all metric columns. RMSE, MAE, and MAPE are lower-is-better; MAPE is shown as a percentage.

### Four Datasets

#### Li-ion

##### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| Severson | 0.0887 ± 0.0000 | 0.0590 ± 0.0000 | 6.47 ± 0.00% |
| DLinear | 0.0539 ± 0.0001 | 0.0443 ± 0.0002 | 4.87 ± 0.01% |
| BatLiNet | 0.0470 ± 0.0007 | 0.0381 ± 0.0009 | 4.10 ± 0.09% |
| PatchTST | 0.0459 ± 0.0020 | 0.0350 ± 0.0016 | 3.78 ± 0.16% |
| Autoformer | 0.0436 ± 0.0016 | 0.0349 ± 0.0010 | 3.86 ± 0.12% |
| MLP | 0.0410 ± 0.0013 | 0.0328 ± 0.0014 | 3.63 ± 0.14% |
| iTransformer | 0.0331 ± 0.0014 | 0.0245 ± 0.0013 | 2.71 ± 0.14% |
| MICN | 0.0326 ± 0.0021 | 0.0237 ± 0.0012 | 2.61 ± 0.13% |
| CNN | 0.0308 ± 0.0004 | 0.0226 ± 0.0003 | 2.48 ± 0.03% |
| HCNN | 0.0314 ± 0.0013 | 0.0222 ± 0.0008 | 2.46 ± 0.08% |
| LSTM | 0.0304 ± 0.0022 | 0.0220 ± 0.0013 | 2.43 ± 0.14% |
| CNN-ASTLSTM | 0.0302 ± 0.0007 | 0.0212 ± 0.0005 | 2.33 ± 0.05% |
| Transformer | 0.0303 ± 0.0009 | 0.0211 ± 0.0007 | 2.33 ± 0.08% |
| BiLSTM | 0.0283 ± 0.0005 | 0.0202 ± 0.0002 | 2.24 ± 0.02% |
| IC2ML | 0.0284 ± 0.0006 | 0.0202 ± 0.0005 | 2.23 ± 0.05% |
| BiGRU | 0.0283 ± 0.0007 | 0.0200 ± 0.0005 | 2.22 ± 0.06% |
| TimeMixer | **0.0281 ± 0.0006** | 0.0202 ± 0.0006 | 2.23 ± 0.06% |
| GRU | 0.0281 ± 0.0008 | **0.0199 ± 0.0007** | **2.20 ± 0.08%** |

##### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| Autoformer | 0.3713 ± 0.0002 | 0.3331 ± 0.0003 | 352.28 ± 1.38% |
| DLinear | 0.3024 ± 0.0012 | 0.2565 ± 0.0006 | 267.27 ± 4.86% |
| Severson | 0.2434 ± 0.0000 | 0.2027 ± 0.0000 | 181.16 ± 0.00% |
| BatLiNet | 0.1656 ± 0.0157 | 0.1417 ± 0.0158 | 189.28 ± 18.02% |
| MICN | 0.1534 ± 0.0010 | 0.1122 ± 0.0010 | 75.58 ± 2.79% |
| PatchTST | 0.0998 ± 0.0033 | 0.0672 ± 0.0028 | 31.25 ± 3.28% |
| MLP | 0.0983 ± 0.0051 | 0.0684 ± 0.0024 | 28.38 ± 2.52% |
| iTransformer | 0.0932 ± 0.0026 | 0.0628 ± 0.0023 | 21.85 ± 2.32% |
| Transformer | 0.0904 ± 0.0115 | 0.0628 ± 0.0084 | 24.45 ± 2.82% |
| LSTM | 0.0903 ± 0.0171 | 0.0595 ± 0.0112 | 19.55 ± 4.49% |
| CNN | 0.0781 ± 0.0025 | 0.0513 ± 0.0018 | 20.59 ± 1.92% |
| GRU | 0.0846 ± 0.0109 | 0.0558 ± 0.0086 | 17.86 ± 2.80% |
| HCNN | 0.0696 ± 0.0019 | 0.0464 ± 0.0015 | 58.57 ± 8.32% |
| TimeMixer | 0.0750 ± 0.0045 | 0.0519 ± 0.0022 | 20.50 ± 2.05% |
| IC2ML | 0.0754 ± 0.0051 | 0.0515 ± 0.0035 | 19.74 ± 2.94% |
| BiGRU | 0.0729 ± 0.0057 | 0.0481 ± 0.0031 | 17.00 ± 1.59% |
| BiLSTM | 0.0757 ± 0.0079 | 0.0484 ± 0.0031 | **16.71 ± 1.51%** |
| CNN-ASTLSTM | **0.0634 ± 0.0031** | **0.0404 ± 0.0023** | 49.49 ± 11.37% |

##### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| DLinear | 657.1648 ± 1.1415 | 421.1658 ± 0.3785 | 91.90 ± 0.89% |
| Autoformer | 494.1630 ± 34.3603 | 283.3882 ± 14.6077 | 63.75 ± 5.26% |
| Severson | 426.5483 ± 0.0000 | 288.8097 ± 0.0000 | 64.85 ± 0.00% |
| PatchTST | 474.4975 ± 18.4636 | 249.8008 ± 17.9458 | 51.70 ± 6.52% |
| iTransformer | 442.6612 ± 43.0281 | 214.3215 ± 15.4555 | 49.28 ± 7.15% |
| MLP | 410.5599 ± 9.3442 | 245.1838 ± 7.7044 | 60.88 ± 4.37% |
| BatLiNet | 433.8485 ± 19.4159 | 249.2227 ± 13.9000 | 35.24 ± 1.39% |
| HCNN | 485.5409 ± 26.9214 | 222.6248 ± 9.0082 | 30.63 ± 1.44% |
| MICN | 405.4890 ± 20.1809 | 194.5459 ± 11.6446 | 45.00 ± 4.55% |
| TimeMixer | 380.8769 ± 20.4289 | 184.7122 ± 8.9964 | 43.42 ± 2.01% |
| LSTM | 379.0283 ± 19.3657 | 192.8145 ± 8.2462 | 41.91 ± 2.25% |
| GRU | 365.4432 ± 25.3909 | 182.6584 ± 10.3783 | 37.45 ± 3.05% |
| BiLSTM | 363.8498 ± 19.4175 | 180.3630 ± 8.3527 | 37.74 ± 2.58% |
| Transformer | 397.6769 ± 27.9441 | 179.5731 ± 9.1095 | 34.63 ± 1.00% |
| IC2ML | 387.1932 ± 13.3224 | 177.6986 ± 7.7100 | 33.74 ± 0.96% |
| CNN-ASTLSTM | 442.3932 ± 47.9710 | 196.5751 ± 11.3569 | **28.06 ± 1.47%** |
| CNN | 363.2264 ± 21.7098 | **172.1728 ± 4.5653** | 36.50 ± 2.38% |
| BiGRU | **348.7108 ± 16.5302** | 173.5165 ± 6.5658 | 35.48 ± 2.67% |

#### CALB

##### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| PatchTST | 0.0224 ± 0.0016 | 0.0158 ± 0.0014 | 1.62 ± 0.14% |
| BatLiNet | 0.0152 ± 0.0004 | 0.0124 ± 0.0004 | 1.27 ± 0.04% |
| DLinear | 0.0086 ± 0.0005 | 0.0060 ± 0.0004 | 0.62 ± 0.04% |
| Severson | 0.0079 ± 0.0000 | 0.0051 ± 0.0000 | 0.53 ± 0.00% |
| CNN-ASTLSTM | 0.0072 ± 0.0002 | 0.0047 ± 0.0002 | 0.49 ± 0.02% |
| MLP | 0.0060 ± 0.0004 | 0.0046 ± 0.0003 | 0.47 ± 0.04% |
| Autoformer | 0.0062 ± 0.0003 | 0.0045 ± 0.0002 | 0.47 ± 0.02% |
| BiLSTM | 0.0057 ± 0.0003 | 0.0041 ± 0.0002 | 0.43 ± 0.02% |
| CNN | 0.0055 ± 0.0004 | 0.0042 ± 0.0003 | 0.43 ± 0.03% |
| LSTM | 0.0056 ± 0.0001 | 0.0041 ± 0.0002 | 0.42 ± 0.03% |
| GRU | 0.0058 ± 0.0005 | 0.0040 ± 0.0003 | 0.41 ± 0.03% |
| MICN | 0.0056 ± 0.0002 | 0.0040 ± 0.0001 | 0.42 ± 0.01% |
| HCNN | 0.0053 ± 0.0001 | 0.0039 ± 0.0002 | 0.41 ± 0.02% |
| iTransformer | 0.0052 ± 0.0002 | 0.0038 ± 0.0001 | 0.40 ± 0.01% |
| Transformer | 0.0053 ± 0.0003 | 0.0038 ± 0.0001 | 0.39 ± 0.01% |
| TimeMixer | 0.0052 ± 0.0002 | 0.0037 ± 0.0001 | 0.39 ± 0.01% |
| BiGRU | **0.0051 ± 0.0004** | 0.0037 ± 0.0002 | 0.39 ± 0.02% |
| IC2ML | 0.0052 ± 0.0004 | **0.0036 ± 0.0002** | **0.38 ± 0.03%** |

##### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| TimeMixer | 0.0307 ± 0.0175 | 0.0305 ± 0.0176 | 3.06 ± 1.76% |
| Autoformer | 0.0273 ± 0.0007 | 0.0273 ± 0.0007 | 2.73 ± 0.07% |
| LSTM | 0.0255 ± 0.0043 | 0.0255 ± 0.0043 | 2.55 ± 0.43% |
| GRU | 0.0255 ± 0.0038 | 0.0255 ± 0.0038 | 2.55 ± 0.38% |
| MLP | 0.0163 ± 0.0139 | 0.0159 ± 0.0141 | 1.59 ± 1.41% |
| BatLiNet | 0.0058 ± 0.0027 | 0.0054 ± 0.0028 | 0.54 ± 0.29% |
| DLinear | 0.0038 ± 0.0006 | 0.0030 ± 0.0005 | 0.30 ± 0.05% |
| Transformer | 0.0026 ± 0.0005 | 0.0022 ± 0.0004 | 0.22 ± 0.04% |
| iTransformer | 0.0025 ± 0.0009 | 0.0021 ± 0.0008 | 0.21 ± 0.08% |
| Severson | 0.0020 ± 0.0000 | 0.0018 ± 0.0000 | 0.18 ± 0.00% |
| PatchTST | 0.0022 ± 0.0005 | 0.0018 ± 0.0004 | 0.18 ± 0.04% |
| IC2ML | 0.0019 ± 0.0006 | 0.0017 ± 0.0007 | 0.17 ± 0.07% |
| CNN-ASTLSTM | 0.0019 ± 0.0004 | 0.0016 ± 0.0004 | 0.16 ± 0.04% |
| CNN | 0.0018 ± 0.0003 | 0.0015 ± 0.0002 | 0.15 ± 0.02% |
| BiGRU | 0.0016 ± 0.0002 | 0.0013 ± 0.0001 | 0.13 ± 0.01% |
| BiLSTM | 0.0015 ± 0.0002 | 0.0012 ± 0.0002 | 0.12 ± 0.02% |
| MICN | 0.0013 ± 0.0005 | 0.0010 ± 0.0005 | 0.10 ± 0.05% |
| HCNN | **0.0013 ± 0.0003** | **0.0010 ± 0.0003** | **0.10 ± 0.03%** |

##### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| DLinear | 361.5422 ± 10.5955 | 324.0481 ± 13.1305 | 26.34 ± 1.14% |
| BatLiNet | 287.6398 ± 49.5520 | 249.2969 ± 46.3183 | 19.98 ± 3.81% |
| Severson | 263.6643 ± 0.0000 | 234.1276 ± 0.0000 | 21.62 ± 0.00% |
| PatchTST | 224.5182 ± 9.5085 | 181.6441 ± 8.1904 | 14.90 ± 0.67% |
| HCNN | 181.3802 ± 18.8313 | 164.4028 ± 15.0564 | 14.34 ± 0.68% |
| Autoformer | 183.2930 ± 5.0500 | 164.2061 ± 3.2385 | 14.04 ± 0.27% |
| IC2ML | 166.8828 ± 7.3884 | 154.9905 ± 9.9430 | 13.77 ± 0.45% |
| CNN | 168.2221 ± 11.3398 | 148.2543 ± 7.6671 | 13.28 ± 0.47% |
| MLP | 162.4681 ± 4.0041 | 151.3387 ± 3.9288 | 13.31 ± 0.11% |
| BiLSTM | 166.7667 ± 11.5042 | 140.5816 ± 3.4163 | 13.05 ± 0.14% |
| TimeMixer | 160.7581 ± 5.2362 | 149.2538 ± 5.1948 | 13.23 ± 0.16% |
| iTransformer | 166.7551 ± 10.1439 | 138.1514 ± 2.5486 | 12.97 ± 0.11% |
| LSTM | 158.5198 ± 1.7628 | 145.0293 ± 3.2521 | 13.12 ± 0.12% |
| GRU | 164.2689 ± 8.4353 | 137.9854 ± 5.0763 | 12.83 ± 0.12% |
| MICN | 162.9383 ± 10.6030 | 136.0664 ± 2.9848 | 12.61 ± 0.29% |
| BiGRU | 160.1677 ± 10.0058 | 135.5630 ± 4.5983 | 12.58 ± 0.58% |
| Transformer | 150.5835 ± 18.6582 | 129.4043 ± 10.1495 | 11.69 ± 1.41% |
| CNN-ASTLSTM | **129.9930 ± 37.6879** | **114.3605 ± 35.8562** | **9.86 ± 2.82%** |

#### Na-ion

##### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| HCNN | 0.0406 ± 0.0004 | 0.0273 ± 0.0007 | 3.12 ± 0.08% |
| LSTM | 0.0388 ± 0.0023 | 0.0272 ± 0.0022 | 3.13 ± 0.24% |
| GRU | 0.0390 ± 0.0021 | 0.0270 ± 0.0019 | 3.10 ± 0.20% |
| TimeMixer | 0.0373 ± 0.0055 | 0.0254 ± 0.0032 | 2.91 ± 0.35% |
| BiGRU | 0.0340 ± 0.0044 | 0.0253 ± 0.0027 | 2.92 ± 0.29% |
| MLP | 0.0366 ± 0.0007 | 0.0252 ± 0.0008 | 2.90 ± 0.09% |
| DLinear | 0.0357 ± 0.0001 | 0.0246 ± 0.0003 | 2.84 ± 0.04% |
| iTransformer | 0.0361 ± 0.0012 | 0.0236 ± 0.0003 | 2.70 ± 0.04% |
| PatchTST | 0.0315 ± 0.0027 | 0.0232 ± 0.0023 | 2.68 ± 0.26% |
| BiLSTM | 0.0332 ± 0.0062 | 0.0228 ± 0.0041 | 2.62 ± 0.45% |
| BatLiNet | 0.0305 ± 0.0012 | 0.0204 ± 0.0004 | 2.33 ± 0.05% |
| Autoformer | 0.0279 ± 0.0005 | 0.0191 ± 0.0006 | 2.23 ± 0.09% |
| MICN | 0.0279 ± 0.0009 | 0.0189 ± 0.0010 | 2.23 ± 0.12% |
| CNN | 0.0257 ± 0.0004 | 0.0189 ± 0.0008 | 2.21 ± 0.09% |
| CNN-ASTLSTM | 0.0252 ± 0.0012 | 0.0181 ± 0.0016 | 2.12 ± 0.18% |
| Transformer | 0.0270 ± 0.0026 | 0.0178 ± 0.0017 | 2.09 ± 0.20% |
| Severson | 0.0239 ± 0.0000 | 0.0158 ± 0.0000 | 1.85 ± 0.00% |
| IC2ML | **0.0208 ± 0.0001** | **0.0123 ± 0.0004** | **1.46 ± 0.04%** |

##### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| DLinear | 0.0648 ± 0.0142 | 0.0509 ± 0.0122 | 5.88 ± 1.40% |
| Autoformer | 0.0521 ± 0.0002 | 0.0394 ± 0.0001 | 4.67 ± 0.01% |
| TimeMixer | 0.0506 ± 0.0020 | 0.0376 ± 0.0016 | 4.35 ± 0.17% |
| CNN | 0.0497 ± 0.0013 | 0.0371 ± 0.0004 | 4.28 ± 0.06% |
| HCNN | 0.0497 ± 0.0010 | 0.0364 ± 0.0006 | 4.23 ± 0.07% |
| CNN-ASTLSTM | 0.0479 ± 0.0037 | 0.0357 ± 0.0029 | 4.14 ± 0.31% |
| MICN | 0.0479 ± 0.0011 | 0.0353 ± 0.0009 | 4.08 ± 0.11% |
| iTransformer | 0.0464 ± 0.0008 | 0.0349 ± 0.0006 | 4.12 ± 0.08% |
| MLP | 0.0470 ± 0.0016 | 0.0345 ± 0.0009 | 4.00 ± 0.12% |
| BatLiNet | 0.0468 ± 0.0017 | 0.0341 ± 0.0015 | 3.95 ± 0.19% |
| IC2ML | 0.0461 ± 0.0039 | 0.0342 ± 0.0025 | 3.97 ± 0.26% |
| BiLSTM | 0.0455 ± 0.0026 | 0.0335 ± 0.0018 | 3.90 ± 0.17% |
| LSTM | 0.0448 ± 0.0035 | 0.0329 ± 0.0024 | 3.84 ± 0.26% |
| BiGRU | 0.0439 ± 0.0019 | 0.0324 ± 0.0014 | 3.78 ± 0.14% |
| GRU | 0.0430 ± 0.0005 | 0.0318 ± 0.0005 | 3.72 ± 0.06% |
| Transformer | 0.0415 ± 0.0003 | 0.0307 ± 0.0002 | 3.58 ± 0.03% |
| Severson | **0.0327 ± 0.0000** | 0.0265 ± 0.0000 | 3.14 ± 0.00% |
| PatchTST | 0.0336 ± 0.0010 | **0.0263 ± 0.0011** | **3.13 ± 0.15%** |

##### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| CNN | 32.6544 ± 1.7111 | 30.2983 ± 1.0210 | 18.88 ± 0.89% |
| GRU | 31.9082 ± 2.2543 | 29.5268 ± 1.3410 | 17.99 ± 1.31% |
| PatchTST | 33.7688 ± 3.6230 | 28.8968 ± 3.2946 | 17.56 ± 2.03% |
| Severson | 32.3217 ± 0.0000 | 27.7462 ± 0.0000 | 17.81 ± 0.00% |
| Autoformer | 31.5470 ± 1.5705 | 27.9832 ± 0.5732 | 17.94 ± 0.66% |
| BiGRU | 31.1202 ± 1.3051 | 29.2437 ± 0.7538 | 17.47 ± 0.41% |
| CNN-ASTLSTM | 30.7456 ± 2.6266 | 28.8887 ± 1.3439 | 17.69 ± 1.18% |
| IC2ML | 30.5636 ± 3.4352 | 28.9260 ± 2.2562 | 17.51 ± 0.87% |
| iTransformer | 31.6871 ± 3.0907 | 28.1804 ± 2.7111 | 17.22 ± 0.97% |
| BatLiNet | 30.7349 ± 1.6170 | 28.5766 ± 1.2444 | 16.97 ± 0.43% |
| HCNN | 29.4244 ± 0.5777 | 28.4259 ± 0.5094 | 17.26 ± 0.18% |
| DLinear | 31.3505 ± 0.1125 | 25.7642 ± 0.2325 | 16.99 ± 0.07% |
| MLP | 30.1898 ± 1.2962 | 27.2257 ± 0.4407 | 17.20 ± 0.42% |
| LSTM | 29.8415 ± 1.5228 | 27.7123 ± 0.7196 | 16.47 ± 0.77% |
| MICN | 29.0705 ± 1.3718 | 27.1892 ± 0.7362 | 17.07 ± 0.46% |
| BiLSTM | 28.6130 ± 0.8142 | 27.6486 ± 0.7217 | 16.71 ± 0.47% |
| TimeMixer | **27.6457 ± 0.7488** | 26.4938 ± 0.6807 | 16.41 ± 0.43% |
| Transformer | 28.1542 ± 3.6330 | **25.0173 ± 4.5655** | **15.18 ± 2.94%** |

#### Zn-ion

##### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| Severson | 0.0715 ± 0.0000 | 0.0495 ± 0.0000 | 978.99 ± 0.00% |
| DLinear | 0.0604 ± 0.0012 | 0.0473 ± 0.0015 | 971.38 ± 4.21% |
| BatLiNet | 0.0806 ± 0.0024 | 0.0639 ± 0.0020 | 944.11 ± 7.82% |
| PatchTST | 0.0790 ± 0.0010 | 0.0632 ± 0.0006 | 906.69 ± 8.03% |
| BiGRU | 0.0573 ± 0.0006 | 0.0429 ± 0.0007 | 957.95 ± 7.12% |
| GRU | 0.0572 ± 0.0011 | 0.0433 ± 0.0004 | 957.27 ± 4.14% |
| MLP | 0.0582 ± 0.0008 | 0.0462 ± 0.0008 | 930.96 ± 8.22% |
| BiLSTM | 0.0569 ± 0.0006 | 0.0435 ± 0.0006 | 955.80 ± 7.19% |
| TimeMixer | 0.0552 ± 0.0016 | 0.0411 ± 0.0007 | 1090.15 ± 60.71% |
| LSTM | 0.0566 ± 0.0004 | 0.0435 ± 0.0002 | 954.21 ± 4.33% |
| MICN | 0.0559 ± 0.0029 | 0.0411 ± 0.0030 | 974.27 ± 13.46% |
| iTransformer | 0.0552 ± 0.0009 | 0.0419 ± 0.0009 | 972.38 ± 7.80% |
| Autoformer | 0.0557 ± 0.0006 | 0.0431 ± 0.0004 | 956.91 ± 4.89% |
| Transformer | 0.0527 ± 0.0027 | 0.0384 ± 0.0024 | 985.16 ± 52.01% |
| CNN-ASTLSTM | 0.0563 ± 0.0007 | 0.0429 ± 0.0010 | 909.60 ± 10.97% |
| CNN | 0.0550 ± 0.0016 | 0.0409 ± 0.0004 | 964.53 ± 12.80% |
| HCNN | 0.0538 ± 0.0004 | 0.0411 ± 0.0008 | **891.82 ± 53.43%** |
| IC2ML | **0.0506 ± 0.0011** | **0.0372 ± 0.0010** | 971.51 ± 14.43% |

##### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| DLinear | 0.1885 ± 0.0439 | 0.1484 ± 0.0442 | 772.92 ± 101.95% |
| Autoformer | 0.1583 ± 0.0002 | 0.1302 ± 0.0007 | 723.55 ± 3.37% |
| MLP | 0.1492 ± 0.0039 | 0.1190 ± 0.0031 | 722.56 ± 28.43% |
| LSTM | 0.1415 ± 0.0049 | 0.1125 ± 0.0044 | 708.63 ± 26.00% |
| GRU | 0.1412 ± 0.0025 | 0.1121 ± 0.0025 | 722.53 ± 29.48% |
| BiGRU | 0.1295 ± 0.0152 | 0.1026 ± 0.0161 | 624.44 ± 158.36% |
| BiLSTM | 0.1192 ± 0.0225 | 0.0929 ± 0.0216 | 656.05 ± 37.49% |
| Transformer | 0.1207 ± 0.0237 | 0.0929 ± 0.0212 | 611.02 ± 191.57% |
| HCNN | 0.1278 ± 0.0168 | 0.0978 ± 0.0171 | 443.35 ± 259.28% |
| BatLiNet | 0.0932 ± 0.0029 | 0.0778 ± 0.0021 | 641.68 ± 23.44% |
| CNN-ASTLSTM | 0.1186 ± 0.0249 | 0.0906 ± 0.0231 | 531.14 ± 137.74% |
| Severson | 0.0925 ± 0.0000 | 0.0757 ± 0.0000 | 540.61 ± 0.00% |
| IC2ML | 0.0888 ± 0.0040 | 0.0669 ± 0.0029 | 338.77 ± 19.99% |
| iTransformer | 0.0799 ± 0.0124 | 0.0604 ± 0.0102 | 543.35 ± 92.69% |
| CNN | 0.0872 ± 0.0064 | 0.0655 ± 0.0051 | 390.92 ± 149.05% |
| TimeMixer | 0.0886 ± 0.0117 | 0.0651 ± 0.0097 | 374.38 ± 63.73% |
| MICN | 0.1104 ± 0.0051 | 0.0821 ± 0.0035 | **255.23 ± 42.45%** |
| PatchTST | **0.0743 ± 0.0036** | **0.0498 ± 0.0037** | 725.18 ± 37.77% |

##### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| iTransformer | 400.8350 ± 0.9193 | 331.9076 ± 8.1840 | 159.18 ± 9.23% |
| MLP | 400.8128 ± 1.7592 | 322.4335 ± 17.1524 | 149.44 ± 18.15% |
| LSTM | 399.8031 ± 0.7016 | 325.4490 ± 6.4834 | 151.89 ± 7.31% |
| BiGRU | 400.3597 ± 1.2082 | 319.3447 ± 14.6099 | 145.00 ± 16.48% |
| DLinear | 419.5346 ± 4.6148 | 287.1526 ± 7.2475 | 105.96 ± 8.44% |
| TimeMixer | 408.4130 ± 15.2340 | 295.6373 ± 27.5797 | 117.68 ± 34.29% |
| BiLSTM | 400.5899 ± 1.8732 | 317.4677 ± 16.2167 | 142.88 ± 18.30% |
| GRU | 399.9932 ± 0.7725 | 318.9993 ± 12.1273 | 144.60 ± 13.68% |
| BatLiNet | 414.4826 ± 0.5985 | 263.5925 ± 0.9001 | 81.85 ± 1.16% |
| CNN-ASTLSTM | 314.0900 ± 31.2201 | 210.3732 ± 25.4263 | 85.98 ± 18.27% |
| HCNN | 293.2005 ± 66.6471 | 191.3029 ± 74.4559 | 83.68 ± 38.72% |
| PatchTST | 315.6581 ± 6.6512 | 200.2309 ± 7.3261 | 72.22 ± 6.79% |
| Autoformer | 268.8958 ± 24.9171 | 186.5861 ± 23.2360 | 90.38 ± 14.73% |
| Transformer | 272.0325 ± 66.1570 | 177.0715 ± 75.5077 | 76.45 ± 39.09% |
| MICN | 263.2702 ± 90.5468 | 155.3700 ± 44.9571 | 51.73 ± 9.31% |
| CNN | 208.9290 ± 12.3716 | 132.0302 ± 15.2837 | 57.50 ± 10.82% |
| IC2ML | 233.6156 ± 38.9599 | 119.7139 ± 20.6861 | **34.68 ± 6.45%** |
| Severson | **148.4920 ± 0.0000** | **103.5360 ± 0.0000** | 42.99 ± 0.00% |

### Four-Level

Four-Level tables use a two-row header: the first row gives the generalization level and the second gives RMSE, MAE, and MAPE. Values within each table use nonbreaking spacing.

**Why RUL has no L1 result:** the L1 test set contains 16 cells from HUST batches 8–9. None reaches the 80% SOH threshold within its recorded lifetime, so no ground-truth EOL or valid RUL test sample can be constructed. These entries are shown as `-`.

#### SOH Trajectory

<table align="center">
<thead>
<tr>
<th align="center" nowrap rowspan="2">Model</th>
<th align="center" nowrap colspan="3">L1</th>
<th align="center" nowrap colspan="3">L2</th>
<th align="center" nowrap colspan="3">L3</th>
<th align="center" nowrap colspan="3">L4</th>
</tr>
<tr>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" nowrap>Severson</td>
<td align="center" nowrap>0.0571&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.0432&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>4.53&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>0.0585&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.0428&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>4.62&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>0.1372&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.1184&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>13.85&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>2.1315&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>1.8763&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>279.89&nbsp;±&nbsp;0.00%</td>
</tr>
<tr>
<td align="center" nowrap>DLinear</td>
<td align="center" nowrap>0.0471&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>0.0413&nbsp;±&nbsp;0.0028</td>
<td align="center" nowrap>4.30&nbsp;±&nbsp;0.29%</td>
<td align="center" nowrap>0.0492&nbsp;±&nbsp;0.0023</td>
<td align="center" nowrap>0.0376&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>4.16&nbsp;±&nbsp;0.27%</td>
<td align="center" nowrap>0.0669&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>0.0601&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>7.09&nbsp;±&nbsp;0.20%</td>
<td align="center" nowrap>0.1837&nbsp;±&nbsp;0.0066</td>
<td align="center" nowrap>0.1661&nbsp;±&nbsp;0.0064</td>
<td align="center" nowrap>137.85&nbsp;±&nbsp;0.82%</td>
</tr>
<tr>
<td align="center" nowrap>PatchTST</td>
<td align="center" nowrap>0.0612&nbsp;±&nbsp;0.0041</td>
<td align="center" nowrap>0.0473&nbsp;±&nbsp;0.0038</td>
<td align="center" nowrap>4.87&nbsp;±&nbsp;0.39%</td>
<td align="center" nowrap>0.0421&nbsp;±&nbsp;0.0062</td>
<td align="center" nowrap>0.0334&nbsp;±&nbsp;0.0049</td>
<td align="center" nowrap>3.61&nbsp;±&nbsp;0.51%</td>
<td align="center" nowrap>0.1084&nbsp;±&nbsp;0.0088</td>
<td align="center" nowrap>0.0974&nbsp;±&nbsp;0.0083</td>
<td align="center" nowrap>11.38&nbsp;±&nbsp;0.98%</td>
<td align="center" nowrap>0.0782&nbsp;±&nbsp;0.0074</td>
<td align="center" nowrap>0.0650&nbsp;±&nbsp;0.0059</td>
<td align="center" nowrap>123.52&nbsp;±&nbsp;2.72%</td>
</tr>
<tr>
<td align="center" nowrap>Autoformer</td>
<td align="center" nowrap>0.0480&nbsp;±&nbsp;0.0020</td>
<td align="center" nowrap>0.0416&nbsp;±&nbsp;0.0019</td>
<td align="center" nowrap>4.32&nbsp;±&nbsp;0.18%</td>
<td align="center" nowrap>0.0369&nbsp;±&nbsp;0.0038</td>
<td align="center" nowrap>0.0286&nbsp;±&nbsp;0.0038</td>
<td align="center" nowrap>3.12&nbsp;±&nbsp;0.40%</td>
<td align="center" nowrap>0.0777&nbsp;±&nbsp;0.0054</td>
<td align="center" nowrap>0.0711&nbsp;±&nbsp;0.0051</td>
<td align="center" nowrap>8.35&nbsp;±&nbsp;0.60%</td>
<td align="center" nowrap>0.0850&nbsp;±&nbsp;0.0038</td>
<td align="center" nowrap>0.0727&nbsp;±&nbsp;0.0029</td>
<td align="center" nowrap>128.07&nbsp;±&nbsp;1.59%</td>
</tr>
<tr>
<td align="center" nowrap>MLP</td>
<td align="center" nowrap>0.0329&nbsp;±&nbsp;0.0010</td>
<td align="center" nowrap>0.0258&nbsp;±&nbsp;0.0009</td>
<td align="center" nowrap>2.73&nbsp;±&nbsp;0.10%</td>
<td align="center" nowrap>0.0359&nbsp;±&nbsp;0.0046</td>
<td align="center" nowrap>0.0288&nbsp;±&nbsp;0.0042</td>
<td align="center" nowrap>3.14&nbsp;±&nbsp;0.45%</td>
<td align="center" nowrap>0.0512&nbsp;±&nbsp;0.0033</td>
<td align="center" nowrap>0.0458&nbsp;±&nbsp;0.0033</td>
<td align="center" nowrap>5.36&nbsp;±&nbsp;0.40%</td>
<td align="center" nowrap>0.1155&nbsp;±&nbsp;0.0464</td>
<td align="center" nowrap>0.0989&nbsp;±&nbsp;0.0402</td>
<td align="center" nowrap>126.95&nbsp;±&nbsp;6.97%</td>
</tr>
<tr>
<td align="center" nowrap>BatLiNet</td>
<td align="center" nowrap>0.0718&nbsp;±&nbsp;0.0042</td>
<td align="center" nowrap>0.0640&nbsp;±&nbsp;0.0040</td>
<td align="center" nowrap>6.54&nbsp;±&nbsp;0.41%</td>
<td align="center" nowrap>0.0346&nbsp;±&nbsp;0.0039</td>
<td align="center" nowrap>0.0284&nbsp;±&nbsp;0.0032</td>
<td align="center" nowrap>3.07&nbsp;±&nbsp;0.34%</td>
<td align="center" nowrap>0.0486&nbsp;±&nbsp;0.0037</td>
<td align="center" nowrap>0.0443&nbsp;±&nbsp;0.0039</td>
<td align="center" nowrap>5.16&nbsp;±&nbsp;0.47%</td>
<td align="center" nowrap>0.0849&nbsp;±&nbsp;0.0042</td>
<td align="center" nowrap>0.0745&nbsp;±&nbsp;0.0040</td>
<td align="center" nowrap>126.54&nbsp;±&nbsp;0.75%</td>
</tr>
<tr>
<td align="center" nowrap>HCNN</td>
<td align="center" nowrap>0.0281&nbsp;±&nbsp;0.0010</td>
<td align="center" nowrap>0.0190&nbsp;±&nbsp;0.0006</td>
<td align="center" nowrap>2.04&nbsp;±&nbsp;0.06%</td>
<td align="center" nowrap>0.0330&nbsp;±&nbsp;0.0047</td>
<td align="center" nowrap>0.0234&nbsp;±&nbsp;0.0050</td>
<td align="center" nowrap>2.59&nbsp;±&nbsp;0.54%</td>
<td align="center" nowrap>0.0796&nbsp;±&nbsp;0.0157</td>
<td align="center" nowrap>0.0738&nbsp;±&nbsp;0.0155</td>
<td align="center" nowrap>8.52&nbsp;±&nbsp;1.84%</td>
<td align="center" nowrap>0.1825&nbsp;±&nbsp;0.1005</td>
<td align="center" nowrap>0.1581&nbsp;±&nbsp;0.0948</td>
<td align="center" nowrap>140.20&nbsp;±&nbsp;13.50%</td>
</tr>
<tr>
<td align="center" nowrap>MICN</td>
<td align="center" nowrap>0.0280&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>0.0194&nbsp;±&nbsp;0.0016</td>
<td align="center" nowrap>2.07&nbsp;±&nbsp;0.16%</td>
<td align="center" nowrap>0.0337&nbsp;±&nbsp;0.0011</td>
<td align="center" nowrap>0.0267&nbsp;±&nbsp;0.0013</td>
<td align="center" nowrap>2.91&nbsp;±&nbsp;0.14%</td>
<td align="center" nowrap>0.0560&nbsp;±&nbsp;0.0029</td>
<td align="center" nowrap>0.0514&nbsp;±&nbsp;0.0029</td>
<td align="center" nowrap>5.91&nbsp;±&nbsp;0.34%</td>
<td align="center" nowrap>0.5033&nbsp;±&nbsp;0.0573</td>
<td align="center" nowrap>0.4691&nbsp;±&nbsp;0.0451</td>
<td align="center" nowrap>176.16&nbsp;±&nbsp;7.61%</td>
</tr>
<tr>
<td align="center" nowrap>BiGRU</td>
<td align="center" nowrap>0.0307&nbsp;±&nbsp;0.0005</td>
<td align="center" nowrap>0.0214&nbsp;±&nbsp;0.0007</td>
<td align="center" nowrap>2.27&nbsp;±&nbsp;0.07%</td>
<td align="center" nowrap>0.0343&nbsp;±&nbsp;0.0023</td>
<td align="center" nowrap>0.0260&nbsp;±&nbsp;0.0020</td>
<td align="center" nowrap>2.84&nbsp;±&nbsp;0.22%</td>
<td align="center" nowrap>0.0540&nbsp;±&nbsp;0.0089</td>
<td align="center" nowrap>0.0481&nbsp;±&nbsp;0.0085</td>
<td align="center" nowrap>5.47&nbsp;±&nbsp;1.02%</td>
<td align="center" nowrap>0.0927&nbsp;±&nbsp;0.0080</td>
<td align="center" nowrap>0.0777&nbsp;±&nbsp;0.0050</td>
<td align="center" nowrap>130.09&nbsp;±&nbsp;1.32%</td>
</tr>
<tr>
<td align="center" nowrap>GRU</td>
<td align="center" nowrap>0.0286&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>0.0187&nbsp;±&nbsp;0.0018</td>
<td align="center" nowrap>2.02&nbsp;±&nbsp;0.17%</td>
<td align="center" nowrap>0.0361&nbsp;±&nbsp;0.0053</td>
<td align="center" nowrap>0.0273&nbsp;±&nbsp;0.0044</td>
<td align="center" nowrap>2.98&nbsp;±&nbsp;0.47%</td>
<td align="center" nowrap>0.0674&nbsp;±&nbsp;0.0060</td>
<td align="center" nowrap>0.0588&nbsp;±&nbsp;0.0058</td>
<td align="center" nowrap>6.73&nbsp;±&nbsp;0.67%</td>
<td align="center" nowrap>0.0867&nbsp;±&nbsp;0.0080</td>
<td align="center" nowrap>0.0727&nbsp;±&nbsp;0.0070</td>
<td align="center" nowrap>129.18&nbsp;±&nbsp;0.97%</td>
</tr>
<tr>
<td align="center" nowrap>LSTM</td>
<td align="center" nowrap>0.0298&nbsp;±&nbsp;0.0009</td>
<td align="center" nowrap>0.0212&nbsp;±&nbsp;0.0014</td>
<td align="center" nowrap>2.27&nbsp;±&nbsp;0.14%</td>
<td align="center" nowrap>0.0338&nbsp;±&nbsp;0.0019</td>
<td align="center" nowrap>0.0256&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>2.81&nbsp;±&nbsp;0.17%</td>
<td align="center" nowrap>0.0654&nbsp;±&nbsp;0.0120</td>
<td align="center" nowrap>0.0605&nbsp;±&nbsp;0.0123</td>
<td align="center" nowrap>6.92&nbsp;±&nbsp;1.45%</td>
<td align="center" nowrap>0.0847&nbsp;±&nbsp;0.0128</td>
<td align="center" nowrap>0.0701&nbsp;±&nbsp;0.0116</td>
<td align="center" nowrap>129.63&nbsp;±&nbsp;1.71%</td>
</tr>
<tr>
<td align="center" nowrap>CNN-ASTLSTM</td>
<td align="center" nowrap>0.0339&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>0.0229&nbsp;±&nbsp;0.0014</td>
<td align="center" nowrap>2.43&nbsp;±&nbsp;0.14%</td>
<td align="center" nowrap>0.0304&nbsp;±&nbsp;0.0029</td>
<td align="center" nowrap>0.0211&nbsp;±&nbsp;0.0022</td>
<td align="center" nowrap>2.33&nbsp;±&nbsp;0.23%</td>
<td align="center" nowrap>0.0575&nbsp;±&nbsp;0.0155</td>
<td align="center" nowrap>0.0521&nbsp;±&nbsp;0.0159</td>
<td align="center" nowrap>6.02&nbsp;±&nbsp;1.84%</td>
<td align="center" nowrap>0.0756&nbsp;±&nbsp;0.0078</td>
<td align="center" nowrap>0.0652&nbsp;±&nbsp;0.0053</td>
<td align="center" nowrap>120.82&nbsp;±&nbsp;2.59%</td>
</tr>
<tr>
<td align="center" nowrap>BiLSTM</td>
<td align="center" nowrap>0.0301&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>0.0204&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>2.17&nbsp;±&nbsp;0.14%</td>
<td align="center" nowrap>0.0320&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>0.0233&nbsp;±&nbsp;0.0020</td>
<td align="center" nowrap>2.56&nbsp;±&nbsp;0.21%</td>
<td align="center" nowrap>0.0548&nbsp;±&nbsp;0.0054</td>
<td align="center" nowrap>0.0493&nbsp;±&nbsp;0.0059</td>
<td align="center" nowrap>5.62&nbsp;±&nbsp;0.72%</td>
<td align="center" nowrap>0.0794&nbsp;±&nbsp;0.0060</td>
<td align="center" nowrap>0.0672&nbsp;±&nbsp;0.0036</td>
<td align="center" nowrap>127.69&nbsp;±&nbsp;3.17%</td>
</tr>
<tr>
<td align="center" nowrap>Transformer</td>
<td align="center" nowrap>0.0286&nbsp;±&nbsp;0.0022</td>
<td align="center" nowrap>0.0184&nbsp;±&nbsp;0.0020</td>
<td align="center" nowrap>1.98&nbsp;±&nbsp;0.21%</td>
<td align="center" nowrap>0.0290&nbsp;±&nbsp;0.0013</td>
<td align="center" nowrap>0.0210&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>2.31&nbsp;±&nbsp;0.13%</td>
<td align="center" nowrap>0.0513&nbsp;±&nbsp;0.0040</td>
<td align="center" nowrap>0.0463&nbsp;±&nbsp;0.0037</td>
<td align="center" nowrap>5.32&nbsp;±&nbsp;0.44%</td>
<td align="center" nowrap>0.0784&nbsp;±&nbsp;0.0070</td>
<td align="center" nowrap>0.0680&nbsp;±&nbsp;0.0049</td>
<td align="center" nowrap>126.13&nbsp;±&nbsp;1.44%</td>
</tr>
<tr>
<td align="center" nowrap>iTransformer</td>
<td align="center" nowrap>0.0285&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>0.0194&nbsp;±&nbsp;0.0013</td>
<td align="center" nowrap>2.08&nbsp;±&nbsp;0.12%</td>
<td align="center" nowrap>0.0353&nbsp;±&nbsp;0.0041</td>
<td align="center" nowrap>0.0267&nbsp;±&nbsp;0.0040</td>
<td align="center" nowrap>2.95&nbsp;±&nbsp;0.44%</td>
<td align="center" nowrap>0.0857&nbsp;±&nbsp;0.0064</td>
<td align="center" nowrap>0.0803&nbsp;±&nbsp;0.0068</td>
<td align="center" nowrap>9.25&nbsp;±&nbsp;0.81%</td>
<td align="center" nowrap><strong>0.0702&nbsp;±&nbsp;0.0028</strong></td>
<td align="center" nowrap><strong>0.0620&nbsp;±&nbsp;0.0024</strong></td>
<td align="center" nowrap><strong>114.81&nbsp;±&nbsp;0.74%</strong></td>
</tr>
<tr>
<td align="center" nowrap>CNN</td>
<td align="center" nowrap>0.0292&nbsp;±&nbsp;0.0016</td>
<td align="center" nowrap>0.0211&nbsp;±&nbsp;0.0021</td>
<td align="center" nowrap>2.25&nbsp;±&nbsp;0.21%</td>
<td align="center" nowrap><strong>0.0261&nbsp;±&nbsp;0.0010</strong></td>
<td align="center" nowrap><strong>0.0185&nbsp;±&nbsp;0.0017</strong></td>
<td align="center" nowrap><strong>2.04&nbsp;±&nbsp;0.18%</strong></td>
<td align="center" nowrap>0.0526&nbsp;±&nbsp;0.0045</td>
<td align="center" nowrap>0.0478&nbsp;±&nbsp;0.0045</td>
<td align="center" nowrap>5.50&nbsp;±&nbsp;0.51%</td>
<td align="center" nowrap>0.1814&nbsp;±&nbsp;0.0918</td>
<td align="center" nowrap>0.1500&nbsp;±&nbsp;0.0768</td>
<td align="center" nowrap>143.71&nbsp;±&nbsp;9.76%</td>
</tr>
<tr>
<td align="center" nowrap>TimeMixer</td>
<td align="center" nowrap><strong>0.0277&nbsp;±&nbsp;0.0010</strong></td>
<td align="center" nowrap><strong>0.0183&nbsp;±&nbsp;0.0011</strong></td>
<td align="center" nowrap><strong>1.97&nbsp;±&nbsp;0.11%</strong></td>
<td align="center" nowrap>0.0321&nbsp;±&nbsp;0.0035</td>
<td align="center" nowrap>0.0231&nbsp;±&nbsp;0.0031</td>
<td align="center" nowrap>2.54&nbsp;±&nbsp;0.32%</td>
<td align="center" nowrap>0.0466&nbsp;±&nbsp;0.0071</td>
<td align="center" nowrap>0.0406&nbsp;±&nbsp;0.0082</td>
<td align="center" nowrap>4.66&nbsp;±&nbsp;0.99%</td>
<td align="center" nowrap>0.3753&nbsp;±&nbsp;0.1287</td>
<td align="center" nowrap>0.3342&nbsp;±&nbsp;0.1190</td>
<td align="center" nowrap>159.20&nbsp;±&nbsp;13.33%</td>
</tr>
<tr>
<td align="center" nowrap>IC2ML</td>
<td align="center" nowrap>0.0278&nbsp;±&nbsp;0.0016</td>
<td align="center" nowrap>0.0186&nbsp;±&nbsp;0.0016</td>
<td align="center" nowrap>2.00&nbsp;±&nbsp;0.17%</td>
<td align="center" nowrap>0.0288&nbsp;±&nbsp;0.0019</td>
<td align="center" nowrap>0.0197&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>2.19&nbsp;±&nbsp;0.27%</td>
<td align="center" nowrap><strong>0.0435&nbsp;±&nbsp;0.0112</strong></td>
<td align="center" nowrap><strong>0.0384&nbsp;±&nbsp;0.0123</strong></td>
<td align="center" nowrap><strong>4.43&nbsp;±&nbsp;1.49%</strong></td>
<td align="center" nowrap>0.0728&nbsp;±&nbsp;0.0114</td>
<td align="center" nowrap>0.0626&nbsp;±&nbsp;0.0108</td>
<td align="center" nowrap>122.09&nbsp;±&nbsp;1.42%</td>
</tr>
</tbody>
</table>

#### SOH Point

<table align="center">
<thead>
<tr>
<th align="center" nowrap rowspan="2">Model</th>
<th align="center" nowrap colspan="3">L1</th>
<th align="center" nowrap colspan="3">L2</th>
<th align="center" nowrap colspan="3">L3</th>
<th align="center" nowrap colspan="3">L4</th>
</tr>
<tr>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" nowrap>DLinear</td>
<td align="center" nowrap>0.1467&nbsp;±&nbsp;0.0104</td>
<td align="center" nowrap>0.0887&nbsp;±&nbsp;0.0062</td>
<td align="center" nowrap>9.59&nbsp;±&nbsp;0.67%</td>
<td align="center" nowrap>0.3742&nbsp;±&nbsp;0.0174</td>
<td align="center" nowrap>0.2720&nbsp;±&nbsp;0.0143</td>
<td align="center" nowrap>31.74&nbsp;±&nbsp;1.60%</td>
<td align="center" nowrap>0.5832&nbsp;±&nbsp;0.0447</td>
<td align="center" nowrap>0.5336&nbsp;±&nbsp;0.0429</td>
<td align="center" nowrap>69.60&nbsp;±&nbsp;5.36%</td>
<td align="center" nowrap>4.1949&nbsp;±&nbsp;0.7657</td>
<td align="center" nowrap>4.1385&nbsp;±&nbsp;0.7526</td>
<td align="center" nowrap>613.01&nbsp;±&nbsp;125.15%</td>
</tr>
<tr>
<td align="center" nowrap>LSTM</td>
<td align="center" nowrap>0.3882&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>0.3847&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>39.53&nbsp;±&nbsp;0.16%</td>
<td align="center" nowrap>0.3316&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>0.3211&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap>35.34&nbsp;±&nbsp;0.16%</td>
<td align="center" nowrap>0.2143&nbsp;±&nbsp;0.0008</td>
<td align="center" nowrap>0.1889&nbsp;±&nbsp;0.0007</td>
<td align="center" nowrap>27.20&nbsp;±&nbsp;0.05%</td>
<td align="center" nowrap>0.3059&nbsp;±&nbsp;0.0013</td>
<td align="center" nowrap>0.2793&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>114.85&nbsp;±&nbsp;0.09%</td>
</tr>
<tr>
<td align="center" nowrap>GRU</td>
<td align="center" nowrap>0.3876&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>0.3841&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>39.46&nbsp;±&nbsp;0.13%</td>
<td align="center" nowrap>0.3310&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>0.3205&nbsp;±&nbsp;0.0012</td>
<td align="center" nowrap>35.27&nbsp;±&nbsp;0.13%</td>
<td align="center" nowrap>0.2140&nbsp;±&nbsp;0.0007</td>
<td align="center" nowrap>0.1886&nbsp;±&nbsp;0.0006</td>
<td align="center" nowrap>27.18&nbsp;±&nbsp;0.04%</td>
<td align="center" nowrap>0.3054&nbsp;±&nbsp;0.0010</td>
<td align="center" nowrap>0.2788&nbsp;±&nbsp;0.0010</td>
<td align="center" nowrap>114.88&nbsp;±&nbsp;0.08%</td>
</tr>
<tr>
<td align="center" nowrap>Severson</td>
<td align="center" nowrap>0.1570&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.1491&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>15.16&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>0.1906&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.1721&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>21.49&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>0.1687&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.1488&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>21.03&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>0.6932&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>0.6589&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>214.22&nbsp;±&nbsp;0.00%</td>
</tr>
<tr>
<td align="center" nowrap>HCNN</td>
<td align="center" nowrap>0.0489&nbsp;±&nbsp;0.0020</td>
<td align="center" nowrap>0.0326&nbsp;±&nbsp;0.0029</td>
<td align="center" nowrap>3.57&nbsp;±&nbsp;0.27%</td>
<td align="center" nowrap>0.0943&nbsp;±&nbsp;0.0252</td>
<td align="center" nowrap>0.0522&nbsp;±&nbsp;0.0236</td>
<td align="center" nowrap>7.37&nbsp;±&nbsp;2.28%</td>
<td align="center" nowrap>0.1852&nbsp;±&nbsp;0.0216</td>
<td align="center" nowrap>0.1526&nbsp;±&nbsp;0.0244</td>
<td align="center" nowrap>27.44&nbsp;±&nbsp;3.85%</td>
<td align="center" nowrap>0.4503&nbsp;±&nbsp;0.2068</td>
<td align="center" nowrap>0.3863&nbsp;±&nbsp;0.1939</td>
<td align="center" nowrap>186.73&nbsp;±&nbsp;27.93%</td>
</tr>
<tr>
<td align="center" nowrap>TimeMixer</td>
<td align="center" nowrap>0.0463&nbsp;±&nbsp;0.0031</td>
<td align="center" nowrap>0.0353&nbsp;±&nbsp;0.0073</td>
<td align="center" nowrap>3.78&nbsp;±&nbsp;0.70%</td>
<td align="center" nowrap>0.0947&nbsp;±&nbsp;0.0052</td>
<td align="center" nowrap>0.0456&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>7.10&nbsp;±&nbsp;0.35%</td>
<td align="center" nowrap>0.1828&nbsp;±&nbsp;0.0222</td>
<td align="center" nowrap>0.1555&nbsp;±&nbsp;0.0236</td>
<td align="center" nowrap>25.68&nbsp;±&nbsp;2.90%</td>
<td align="center" nowrap>1.0872&nbsp;±&nbsp;0.6996</td>
<td align="center" nowrap>1.0268&nbsp;±&nbsp;0.7108</td>
<td align="center" nowrap>220.77&nbsp;±&nbsp;56.96%</td>
</tr>
<tr>
<td align="center" nowrap>MLP</td>
<td align="center" nowrap>0.0498&nbsp;±&nbsp;0.0035</td>
<td align="center" nowrap>0.0360&nbsp;±&nbsp;0.0086</td>
<td align="center" nowrap>3.89&nbsp;±&nbsp;0.82%</td>
<td align="center" nowrap>0.1130&nbsp;±&nbsp;0.0084</td>
<td align="center" nowrap>0.0593&nbsp;±&nbsp;0.0073</td>
<td align="center" nowrap>8.98&nbsp;±&nbsp;0.90%</td>
<td align="center" nowrap>0.1601&nbsp;±&nbsp;0.0192</td>
<td align="center" nowrap>0.1219&nbsp;±&nbsp;0.0209</td>
<td align="center" nowrap>22.26&nbsp;±&nbsp;3.16%</td>
<td align="center" nowrap>0.6440&nbsp;±&nbsp;0.3080</td>
<td align="center" nowrap>0.6155&nbsp;±&nbsp;0.3078</td>
<td align="center" nowrap>145.01&nbsp;±&nbsp;48.09%</td>
</tr>
<tr>
<td align="center" nowrap>PatchTST</td>
<td align="center" nowrap>0.0455&nbsp;±&nbsp;0.0042</td>
<td align="center" nowrap>0.0316&nbsp;±&nbsp;0.0022</td>
<td align="center" nowrap>3.44&nbsp;±&nbsp;0.26%</td>
<td align="center" nowrap>0.1046&nbsp;±&nbsp;0.0153</td>
<td align="center" nowrap>0.0683&nbsp;±&nbsp;0.0189</td>
<td align="center" nowrap>9.26&nbsp;±&nbsp;2.00%</td>
<td align="center" nowrap>0.1986&nbsp;±&nbsp;0.0207</td>
<td align="center" nowrap>0.1624&nbsp;±&nbsp;0.0215</td>
<td align="center" nowrap>29.49&nbsp;±&nbsp;3.57%</td>
<td align="center" nowrap>0.1939&nbsp;±&nbsp;0.0286</td>
<td align="center" nowrap>0.1588&nbsp;±&nbsp;0.0338</td>
<td align="center" nowrap>135.72&nbsp;±&nbsp;9.31%</td>
</tr>
<tr>
<td align="center" nowrap>Transformer</td>
<td align="center" nowrap>0.0508&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>0.0321&nbsp;±&nbsp;0.0030</td>
<td align="center" nowrap>3.54&nbsp;±&nbsp;0.28%</td>
<td align="center" nowrap>0.0950&nbsp;±&nbsp;0.0149</td>
<td align="center" nowrap>0.0463&nbsp;±&nbsp;0.0063</td>
<td align="center" nowrap>7.13&nbsp;±&nbsp;1.03%</td>
<td align="center" nowrap>0.1937&nbsp;±&nbsp;0.0263</td>
<td align="center" nowrap>0.1547&nbsp;±&nbsp;0.0267</td>
<td align="center" nowrap>28.48&nbsp;±&nbsp;4.73%</td>
<td align="center" nowrap>0.1905&nbsp;±&nbsp;0.0281</td>
<td align="center" nowrap>0.1475&nbsp;±&nbsp;0.0360</td>
<td align="center" nowrap>143.49&nbsp;±&nbsp;12.85%</td>
</tr>
<tr>
<td align="center" nowrap>BiLSTM</td>
<td align="center" nowrap>0.0479&nbsp;±&nbsp;0.0046</td>
<td align="center" nowrap>0.0331&nbsp;±&nbsp;0.0054</td>
<td align="center" nowrap>3.62&nbsp;±&nbsp;0.55%</td>
<td align="center" nowrap>0.1012&nbsp;±&nbsp;0.0161</td>
<td align="center" nowrap>0.0517&nbsp;±&nbsp;0.0125</td>
<td align="center" nowrap>7.91&nbsp;±&nbsp;1.63%</td>
<td align="center" nowrap>0.1754&nbsp;±&nbsp;0.0241</td>
<td align="center" nowrap>0.1403&nbsp;±&nbsp;0.0233</td>
<td align="center" nowrap>25.34&nbsp;±&nbsp;4.46%</td>
<td align="center" nowrap>0.2018&nbsp;±&nbsp;0.0161</td>
<td align="center" nowrap>0.1437&nbsp;±&nbsp;0.0123</td>
<td align="center" nowrap>160.88&nbsp;±&nbsp;3.94%</td>
</tr>
<tr>
<td align="center" nowrap>MICN</td>
<td align="center" nowrap>0.0471&nbsp;±&nbsp;0.0025</td>
<td align="center" nowrap>0.0354&nbsp;±&nbsp;0.0064</td>
<td align="center" nowrap>3.80&nbsp;±&nbsp;0.59%</td>
<td align="center" nowrap>0.1066&nbsp;±&nbsp;0.0103</td>
<td align="center" nowrap>0.0549&nbsp;±&nbsp;0.0056</td>
<td align="center" nowrap>8.37&nbsp;±&nbsp;0.79%</td>
<td align="center" nowrap>0.1710&nbsp;±&nbsp;0.0043</td>
<td align="center" nowrap>0.1318&nbsp;±&nbsp;0.0049</td>
<td align="center" nowrap>24.83&nbsp;±&nbsp;0.86%</td>
<td align="center" nowrap>0.1869&nbsp;±&nbsp;0.0204</td>
<td align="center" nowrap>0.1472&nbsp;±&nbsp;0.0254</td>
<td align="center" nowrap>160.30&nbsp;±&nbsp;1.58%</td>
</tr>
<tr>
<td align="center" nowrap>iTransformer</td>
<td align="center" nowrap>0.0481&nbsp;±&nbsp;0.0018</td>
<td align="center" nowrap>0.0326&nbsp;±&nbsp;0.0066</td>
<td align="center" nowrap>3.55&nbsp;±&nbsp;0.62%</td>
<td align="center" nowrap>0.0976&nbsp;±&nbsp;0.0056</td>
<td align="center" nowrap>0.0496&nbsp;±&nbsp;0.0063</td>
<td align="center" nowrap>7.56&nbsp;±&nbsp;0.74%</td>
<td align="center" nowrap>0.1827&nbsp;±&nbsp;0.0154</td>
<td align="center" nowrap>0.1381&nbsp;±&nbsp;0.0137</td>
<td align="center" nowrap>26.30&nbsp;±&nbsp;2.58%</td>
<td align="center" nowrap>0.1803&nbsp;±&nbsp;0.0139</td>
<td align="center" nowrap>0.1305&nbsp;±&nbsp;0.0054</td>
<td align="center" nowrap>152.82&nbsp;±&nbsp;5.04%</td>
</tr>
<tr>
<td align="center" nowrap>Autoformer</td>
<td align="center" nowrap>0.3893&nbsp;±&nbsp;0.0019</td>
<td align="center" nowrap>0.3857&nbsp;±&nbsp;0.0019</td>
<td align="center" nowrap>39.64&nbsp;±&nbsp;0.19%</td>
<td align="center" nowrap>0.3325&nbsp;±&nbsp;0.0018</td>
<td align="center" nowrap>0.3221&nbsp;±&nbsp;0.0018</td>
<td align="center" nowrap>35.44&nbsp;±&nbsp;0.19%</td>
<td align="center" nowrap>0.2149&nbsp;±&nbsp;0.0010</td>
<td align="center" nowrap>0.1894&nbsp;±&nbsp;0.0009</td>
<td align="center" nowrap>27.24&nbsp;±&nbsp;0.06%</td>
<td align="center" nowrap>0.3068&nbsp;±&nbsp;0.0016</td>
<td align="center" nowrap>0.2801&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap><strong>114.78&nbsp;±&nbsp;0.11%</strong></td>
</tr>
<tr>
<td align="center" nowrap>BiGRU</td>
<td align="center" nowrap>0.0438&nbsp;±&nbsp;0.0013</td>
<td align="center" nowrap>0.0316&nbsp;±&nbsp;0.0044</td>
<td align="center" nowrap>3.41&nbsp;±&nbsp;0.42%</td>
<td align="center" nowrap>0.0848&nbsp;±&nbsp;0.0064</td>
<td align="center" nowrap>0.0368&nbsp;±&nbsp;0.0017</td>
<td align="center" nowrap>6.01&nbsp;±&nbsp;0.33%</td>
<td align="center" nowrap>0.1867&nbsp;±&nbsp;0.0248</td>
<td align="center" nowrap>0.1512&nbsp;±&nbsp;0.0271</td>
<td align="center" nowrap>27.21&nbsp;±&nbsp;4.49%</td>
<td align="center" nowrap><strong>0.1692&nbsp;±&nbsp;0.0063</strong></td>
<td align="center" nowrap>0.1362&nbsp;±&nbsp;0.0112</td>
<td align="center" nowrap>165.38&nbsp;±&nbsp;5.27%</td>
</tr>
<tr>
<td align="center" nowrap>IC2ML</td>
<td align="center" nowrap>0.0451&nbsp;±&nbsp;0.0040</td>
<td align="center" nowrap>0.0312&nbsp;±&nbsp;0.0066</td>
<td align="center" nowrap>3.39&nbsp;±&nbsp;0.65%</td>
<td align="center" nowrap>0.0907&nbsp;±&nbsp;0.0077</td>
<td align="center" nowrap>0.0498&nbsp;±&nbsp;0.0105</td>
<td align="center" nowrap>7.48&nbsp;±&nbsp;1.26%</td>
<td align="center" nowrap>0.1727&nbsp;±&nbsp;0.0515</td>
<td align="center" nowrap>0.1403&nbsp;±&nbsp;0.0560</td>
<td align="center" nowrap>24.01&nbsp;±&nbsp;7.92%</td>
<td align="center" nowrap>0.1744&nbsp;±&nbsp;0.0255</td>
<td align="center" nowrap><strong>0.1303&nbsp;±&nbsp;0.0155</strong></td>
<td align="center" nowrap>140.44&nbsp;±&nbsp;17.42%</td>
</tr>
<tr>
<td align="center" nowrap>CNN</td>
<td align="center" nowrap>0.0447&nbsp;±&nbsp;0.0015</td>
<td align="center" nowrap><strong>0.0296&nbsp;±&nbsp;0.0008</strong></td>
<td align="center" nowrap><strong>3.24&nbsp;±&nbsp;0.07%</strong></td>
<td align="center" nowrap>0.0828&nbsp;±&nbsp;0.0060</td>
<td align="center" nowrap>0.0446&nbsp;±&nbsp;0.0056</td>
<td align="center" nowrap>6.70&nbsp;±&nbsp;0.73%</td>
<td align="center" nowrap>0.1640&nbsp;±&nbsp;0.0145</td>
<td align="center" nowrap>0.1254&nbsp;±&nbsp;0.0118</td>
<td align="center" nowrap>23.71&nbsp;±&nbsp;2.25%</td>
<td align="center" nowrap>0.2938&nbsp;±&nbsp;0.0965</td>
<td align="center" nowrap>0.2553&nbsp;±&nbsp;0.0890</td>
<td align="center" nowrap>175.03&nbsp;±&nbsp;11.05%</td>
</tr>
<tr>
<td align="center" nowrap>BatLiNet</td>
<td align="center" nowrap>0.0987&nbsp;±&nbsp;0.0409</td>
<td align="center" nowrap>0.0904&nbsp;±&nbsp;0.0402</td>
<td align="center" nowrap>9.25&nbsp;±&nbsp;3.98%</td>
<td align="center" nowrap>0.1133&nbsp;±&nbsp;0.0161</td>
<td align="center" nowrap>0.0766&nbsp;±&nbsp;0.0259</td>
<td align="center" nowrap>10.49&nbsp;±&nbsp;2.68%</td>
<td align="center" nowrap><strong>0.1410&nbsp;±&nbsp;0.0182</strong></td>
<td align="center" nowrap><strong>0.1156&nbsp;±&nbsp;0.0194</strong></td>
<td align="center" nowrap><strong>17.38&nbsp;±&nbsp;1.89%</strong></td>
<td align="center" nowrap>0.2230&nbsp;±&nbsp;0.0450</td>
<td align="center" nowrap>0.1780&nbsp;±&nbsp;0.0444</td>
<td align="center" nowrap>129.64&nbsp;±&nbsp;13.54%</td>
</tr>
<tr>
<td align="center" nowrap>CNN-ASTLSTM</td>
<td align="center" nowrap><strong>0.0432&nbsp;±&nbsp;0.0019</strong></td>
<td align="center" nowrap>0.0314&nbsp;±&nbsp;0.0027</td>
<td align="center" nowrap>3.39&nbsp;±&nbsp;0.27%</td>
<td align="center" nowrap><strong>0.0813&nbsp;±&nbsp;0.0086</strong></td>
<td align="center" nowrap><strong>0.0353&nbsp;±&nbsp;0.0058</strong></td>
<td align="center" nowrap><strong>5.76&nbsp;±&nbsp;0.81%</strong></td>
<td align="center" nowrap>0.1725&nbsp;±&nbsp;0.0260</td>
<td align="center" nowrap>0.1345&nbsp;±&nbsp;0.0302</td>
<td align="center" nowrap>24.80&nbsp;±&nbsp;3.59%</td>
<td align="center" nowrap>0.4413&nbsp;±&nbsp;0.1331</td>
<td align="center" nowrap>0.4154&nbsp;±&nbsp;0.1345</td>
<td align="center" nowrap>139.76&nbsp;±&nbsp;17.06%</td>
</tr>
</tbody>
</table>

#### RUL

<table align="center">
<thead>
<tr>
<th align="center" nowrap rowspan="2">Model</th>
<th align="center" nowrap colspan="3">L1</th>
<th align="center" nowrap colspan="3">L2</th>
<th align="center" nowrap colspan="3">L3</th>
<th align="center" nowrap colspan="3">L4</th>
</tr>
<tr>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" nowrap>DLinear</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>496.7614&nbsp;±&nbsp;51.2077</td>
<td align="center" nowrap>469.6271&nbsp;±&nbsp;53.6518</td>
<td align="center" nowrap>60.08&nbsp;±&nbsp;7.43%</td>
<td align="center" nowrap>427.8703&nbsp;±&nbsp;9.9304</td>
<td align="center" nowrap>417.6275&nbsp;±&nbsp;9.5408</td>
<td align="center" nowrap>145.36&nbsp;±&nbsp;3.36%</td>
<td align="center" nowrap>1209.4298&nbsp;±&nbsp;175.9599</td>
<td align="center" nowrap>1120.5731&nbsp;±&nbsp;179.3002</td>
<td align="center" nowrap>528.37&nbsp;±&nbsp;95.90%</td>
</tr>
<tr>
<td align="center" nowrap>Severson</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>434.8972&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>403.6044&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>50.58&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>679.5745&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>626.0155&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>204.86&nbsp;±&nbsp;0.00%</td>
<td align="center" nowrap>798.7553&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>709.5113&nbsp;±&nbsp;0.0000</td>
<td align="center" nowrap>300.49&nbsp;±&nbsp;0.00%</td>
</tr>
<tr>
<td align="center" nowrap>CNN-ASTLSTM</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>338.0768&nbsp;±&nbsp;48.3563</td>
<td align="center" nowrap>299.3652&nbsp;±&nbsp;50.2934</td>
<td align="center" nowrap>36.29&nbsp;±&nbsp;6.52%</td>
<td align="center" nowrap>503.7686&nbsp;±&nbsp;90.8344</td>
<td align="center" nowrap>425.1637&nbsp;±&nbsp;103.6213</td>
<td align="center" nowrap>146.60&nbsp;±&nbsp;43.23%</td>
<td align="center" nowrap>1259.1658&nbsp;±&nbsp;628.3566</td>
<td align="center" nowrap>1220.8645&nbsp;±&nbsp;628.1370</td>
<td align="center" nowrap>712.03&nbsp;±&nbsp;353.47%</td>
</tr>
<tr>
<td align="center" nowrap>MICN</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>328.0254&nbsp;±&nbsp;43.4196</td>
<td align="center" nowrap>298.2004&nbsp;±&nbsp;50.3530</td>
<td align="center" nowrap>37.40&nbsp;±&nbsp;7.32%</td>
<td align="center" nowrap>344.7130&nbsp;±&nbsp;39.7386</td>
<td align="center" nowrap>316.1951&nbsp;±&nbsp;33.7296</td>
<td align="center" nowrap>101.66&nbsp;±&nbsp;3.91%</td>
<td align="center" nowrap>10913.2146&nbsp;±&nbsp;9094.2005</td>
<td align="center" nowrap>10676.7444&nbsp;±&nbsp;8942.3455</td>
<td align="center" nowrap>5816.67&nbsp;±&nbsp;4806.62%</td>
</tr>
<tr>
<td align="center" nowrap>BiLSTM</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>339.9262&nbsp;±&nbsp;14.6521</td>
<td align="center" nowrap>302.7785&nbsp;±&nbsp;21.7836</td>
<td align="center" nowrap>37.28&nbsp;±&nbsp;3.13%</td>
<td align="center" nowrap>468.7000&nbsp;±&nbsp;87.2975</td>
<td align="center" nowrap>423.3654&nbsp;±&nbsp;110.8046</td>
<td align="center" nowrap>150.79&nbsp;±&nbsp;46.97%</td>
<td align="center" nowrap>493.1609&nbsp;±&nbsp;17.7687</td>
<td align="center" nowrap>468.7247&nbsp;±&nbsp;21.3394</td>
<td align="center" nowrap>274.53&nbsp;±&nbsp;14.97%</td>
</tr>
<tr>
<td align="center" nowrap>CNN</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>300.0389&nbsp;±&nbsp;12.3066</td>
<td align="center" nowrap>270.8816&nbsp;±&nbsp;17.6545</td>
<td align="center" nowrap>33.98&nbsp;±&nbsp;2.78%</td>
<td align="center" nowrap>385.4259&nbsp;±&nbsp;34.2367</td>
<td align="center" nowrap>363.8583&nbsp;±&nbsp;35.0047</td>
<td align="center" nowrap>132.51&nbsp;±&nbsp;11.81%</td>
<td align="center" nowrap>1046.0253&nbsp;±&nbsp;909.7172</td>
<td align="center" nowrap>911.1057&nbsp;±&nbsp;838.0793</td>
<td align="center" nowrap>511.69&nbsp;±&nbsp;479.22%</td>
</tr>
<tr>
<td align="center" nowrap>BiGRU</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>298.9698&nbsp;±&nbsp;23.3529</td>
<td align="center" nowrap>260.8443&nbsp;±&nbsp;20.5333</td>
<td align="center" nowrap>32.42&nbsp;±&nbsp;2.87%</td>
<td align="center" nowrap>695.6169&nbsp;±&nbsp;317.0543</td>
<td align="center" nowrap>575.5553&nbsp;±&nbsp;215.4128</td>
<td align="center" nowrap>210.99&nbsp;±&nbsp;88.39%</td>
<td align="center" nowrap>576.1844&nbsp;±&nbsp;152.1226</td>
<td align="center" nowrap>549.5131&nbsp;±&nbsp;147.8781</td>
<td align="center" nowrap>324.89&nbsp;±&nbsp;94.77%</td>
</tr>
<tr>
<td align="center" nowrap>LSTM</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>308.4121&nbsp;±&nbsp;37.2353</td>
<td align="center" nowrap>268.6224&nbsp;±&nbsp;36.7905</td>
<td align="center" nowrap>32.83&nbsp;±&nbsp;4.76%</td>
<td align="center" nowrap>409.7756&nbsp;±&nbsp;63.6946</td>
<td align="center" nowrap>391.1326&nbsp;±&nbsp;62.4872</td>
<td align="center" nowrap>141.98&nbsp;±&nbsp;19.21%</td>
<td align="center" nowrap>639.9581&nbsp;±&nbsp;308.6743</td>
<td align="center" nowrap>612.9893&nbsp;±&nbsp;297.3166</td>
<td align="center" nowrap>362.49&nbsp;±&nbsp;181.17%</td>
</tr>
<tr>
<td align="center" nowrap>GRU</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>333.7321&nbsp;±&nbsp;21.0722</td>
<td align="center" nowrap>298.3029&nbsp;±&nbsp;24.7871</td>
<td align="center" nowrap>36.86&nbsp;±&nbsp;3.34%</td>
<td align="center" nowrap>368.6274&nbsp;±&nbsp;41.3275</td>
<td align="center" nowrap>341.9509&nbsp;±&nbsp;50.5913</td>
<td align="center" nowrap>117.50&nbsp;±&nbsp;19.46%</td>
<td align="center" nowrap>584.8020&nbsp;±&nbsp;105.3485</td>
<td align="center" nowrap>551.4545&nbsp;±&nbsp;88.0949</td>
<td align="center" nowrap>332.88&nbsp;±&nbsp;64.68%</td>
</tr>
<tr>
<td align="center" nowrap>iTransformer</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>295.0410&nbsp;±&nbsp;33.0197</td>
<td align="center" nowrap>252.5808&nbsp;±&nbsp;27.2628</td>
<td align="center" nowrap>30.77&nbsp;±&nbsp;2.92%</td>
<td align="center" nowrap>348.4696&nbsp;±&nbsp;45.4669</td>
<td align="center" nowrap>330.2482&nbsp;±&nbsp;50.3869</td>
<td align="center" nowrap>109.01&nbsp;±&nbsp;20.50%</td>
<td align="center" nowrap>1502.6243&nbsp;±&nbsp;846.1682</td>
<td align="center" nowrap>1426.7870&nbsp;±&nbsp;880.3153</td>
<td align="center" nowrap>811.17&nbsp;±&nbsp;492.71%</td>
</tr>
<tr>
<td align="center" nowrap>TimeMixer</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>307.8619&nbsp;±&nbsp;23.2150</td>
<td align="center" nowrap>269.3463&nbsp;±&nbsp;24.9043</td>
<td align="center" nowrap>32.56&nbsp;±&nbsp;3.31%</td>
<td align="center" nowrap>274.3424&nbsp;±&nbsp;21.3195</td>
<td align="center" nowrap>239.1558&nbsp;±&nbsp;17.8233</td>
<td align="center" nowrap>80.51&nbsp;±&nbsp;7.75%</td>
<td align="center" nowrap>778.2451&nbsp;±&nbsp;476.9883</td>
<td align="center" nowrap>654.1992&nbsp;±&nbsp;350.1715</td>
<td align="center" nowrap>374.01&nbsp;±&nbsp;206.82%</td>
</tr>
<tr>
<td align="center" nowrap>BatLiNet</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>267.8360&nbsp;±&nbsp;72.8579</td>
<td align="center" nowrap>238.5640&nbsp;±&nbsp;74.2396</td>
<td align="center" nowrap>29.72&nbsp;±&nbsp;9.26%</td>
<td align="center" nowrap>333.6476&nbsp;±&nbsp;43.5252</td>
<td align="center" nowrap>324.9327&nbsp;±&nbsp;42.7147</td>
<td align="center" nowrap>110.42&nbsp;±&nbsp;13.37%</td>
<td align="center" nowrap>724.4295&nbsp;±&nbsp;535.4825</td>
<td align="center" nowrap>654.1763&nbsp;±&nbsp;558.1718</td>
<td align="center" nowrap>359.43&nbsp;±&nbsp;340.17%</td>
</tr>
<tr>
<td align="center" nowrap>Autoformer</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>303.6639&nbsp;±&nbsp;33.2659</td>
<td align="center" nowrap>263.1750&nbsp;±&nbsp;33.6629</td>
<td align="center" nowrap>32.45&nbsp;±&nbsp;4.34%</td>
<td align="center" nowrap>277.2419&nbsp;±&nbsp;20.5152</td>
<td align="center" nowrap>223.9837&nbsp;±&nbsp;20.5496</td>
<td align="center" nowrap>76.84&nbsp;±&nbsp;6.63%</td>
<td align="center" nowrap>497.2503&nbsp;±&nbsp;25.7991</td>
<td align="center" nowrap>470.0591&nbsp;±&nbsp;25.1792</td>
<td align="center" nowrap>274.29&nbsp;±&nbsp;18.45%</td>
</tr>
<tr>
<td align="center" nowrap>Transformer</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>297.8803&nbsp;±&nbsp;26.8746</td>
<td align="center" nowrap>258.9072&nbsp;±&nbsp;25.4522</td>
<td align="center" nowrap>31.41&nbsp;±&nbsp;2.81%</td>
<td align="center" nowrap>251.7011&nbsp;±&nbsp;28.0436</td>
<td align="center" nowrap>217.0306&nbsp;±&nbsp;36.6630</td>
<td align="center" nowrap>64.32&nbsp;±&nbsp;11.24%</td>
<td align="center" nowrap>520.2197&nbsp;±&nbsp;38.5899</td>
<td align="center" nowrap>498.0100&nbsp;±&nbsp;36.1977</td>
<td align="center" nowrap>295.37&nbsp;±&nbsp;26.16%</td>
</tr>
<tr>
<td align="center" nowrap>IC2ML</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>364.7868&nbsp;±&nbsp;33.9505</td>
<td align="center" nowrap>332.5235&nbsp;±&nbsp;39.1318</td>
<td align="center" nowrap>41.31&nbsp;±&nbsp;6.16%</td>
<td align="center" nowrap>230.6151&nbsp;±&nbsp;44.5424</td>
<td align="center" nowrap>184.7533&nbsp;±&nbsp;52.5924</td>
<td align="center" nowrap><strong>56.93&nbsp;±&nbsp;21.27%</strong></td>
<td align="center" nowrap>413.2107&nbsp;±&nbsp;47.2969</td>
<td align="center" nowrap>358.3383&nbsp;±&nbsp;60.7985</td>
<td align="center" nowrap>186.66&nbsp;±&nbsp;48.34%</td>
</tr>
<tr>
<td align="center" nowrap>MLP</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>293.2709&nbsp;±&nbsp;35.5950</td>
<td align="center" nowrap>256.7387&nbsp;±&nbsp;34.7389</td>
<td align="center" nowrap>31.08&nbsp;±&nbsp;4.27%</td>
<td align="center" nowrap><strong>202.9692&nbsp;±&nbsp;10.7287</strong></td>
<td align="center" nowrap><strong>180.5774&nbsp;±&nbsp;11.6868</strong></td>
<td align="center" nowrap>64.86&nbsp;±&nbsp;4.66%</td>
<td align="center" nowrap>404.8696&nbsp;±&nbsp;21.0490</td>
<td align="center" nowrap>372.4896&nbsp;±&nbsp;35.6333</td>
<td align="center" nowrap>201.36&nbsp;±&nbsp;29.14%</td>
</tr>
<tr>
<td align="center" nowrap>PatchTST</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap><strong>247.4517&nbsp;±&nbsp;45.4220</strong></td>
<td align="center" nowrap><strong>208.1265&nbsp;±&nbsp;43.6308</strong></td>
<td align="center" nowrap><strong>25.81&nbsp;±&nbsp;4.82%</strong></td>
<td align="center" nowrap>526.9574&nbsp;±&nbsp;165.5197</td>
<td align="center" nowrap>466.4516&nbsp;±&nbsp;115.7790</td>
<td align="center" nowrap>159.55&nbsp;±&nbsp;24.54%</td>
<td align="center" nowrap>443.4222&nbsp;±&nbsp;53.5076</td>
<td align="center" nowrap>393.5300&nbsp;±&nbsp;44.9322</td>
<td align="center" nowrap>211.68&nbsp;±&nbsp;30.94%</td>
</tr>
<tr>
<td align="center" nowrap>HCNN</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>-</td>
<td align="center" nowrap>289.2646&nbsp;±&nbsp;30.7214</td>
<td align="center" nowrap>252.5065&nbsp;±&nbsp;30.6503</td>
<td align="center" nowrap>30.50&nbsp;±&nbsp;3.82%</td>
<td align="center" nowrap>386.9561&nbsp;±&nbsp;67.9824</td>
<td align="center" nowrap>366.0509&nbsp;±&nbsp;65.8326</td>
<td align="center" nowrap>128.32&nbsp;±&nbsp;27.04%</td>
<td align="center" nowrap><strong>395.2050&nbsp;±&nbsp;41.7319</strong></td>
<td align="center" nowrap><strong>334.0657&nbsp;±&nbsp;71.6026</strong></td>
<td align="center" nowrap><strong>167.43&nbsp;±&nbsp;59.23%</strong></td>
</tr>
</tbody>
</table>

### CMU eVTOL Scenario Evaluation

Existing Four-Level checkpoints are evaluated without retraining on 22 cells from [CMU eVTOL](https://doi.org/10.1184/R1/14226830). Discharge current from complete capacity tests is integrated over time and divided by the 3.0 Ah nominal capacity for SOH. SOH Point uses 443 measured capacity-test points; SOH Trajectory labels are linearly interpolated between adjacent tests; RUL uses only the six cells observed crossing 80% SOH, with EOL at the first below-threshold capacity test. SOH Trajectory and RUL use the first 100 cycles as history windows.

#### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| PatchTST | 0.0803 ± 0.0104 | 0.0708 ± 0.0087 | 7.73 ± 0.94% |
| HCNN | 0.0586 ± 0.0154 | 0.0469 ± 0.0138 | 5.40 ± 1.59% |
| Severson | 0.0552 ± 0.0000 | 0.0455 ± 0.0000 | 5.08 ± 0.00% |
| Autoformer | 0.0522 ± 0.0051 | 0.0422 ± 0.0046 | 4.86 ± 0.53% |
| DLinear | 0.0449 ± 0.0009 | 0.0355 ± 0.0006 | 4.11 ± 0.07% |
| MLP | 0.0390 ± 0.0018 | 0.0314 ± 0.0019 | 3.56 ± 0.21% |
| GRU | 0.0326 ± 0.0110 | 0.0250 ± 0.0075 | 2.84 ± 0.88% |
| LSTM | 0.0327 ± 0.0041 | 0.0247 ± 0.0033 | 2.80 ± 0.38% |
| BiLSTM | 0.0328 ± 0.0070 | 0.0243 ± 0.0048 | 2.76 ± 0.57% |
| Transformer | 0.0311 ± 0.0042 | 0.0246 ± 0.0045 | 2.74 ± 0.48% |
| BiGRU | 0.0284 ± 0.0043 | 0.0232 ± 0.0047 | 2.59 ± 0.53% |
| CNN | 0.0293 ± 0.0014 | 0.0214 ± 0.0019 | 2.45 ± 0.22% |
| MICN | 0.0279 ± 0.0021 | 0.0214 ± 0.0017 | 2.43 ± 0.21% |
| IC2ML | 0.0277 ± 0.0066 | 0.0195 ± 0.0034 | 2.21 ± 0.40% |
| iTransformer | 0.0238 ± 0.0026 | 0.0185 ± 0.0028 | 2.08 ± 0.30% |
| TimeMixer | 0.0247 ± 0.0038 | 0.0183 ± 0.0030 | 2.06 ± 0.34% |
| CNN-ASTLSTM | 0.0238 ± 0.0024 | 0.0184 ± 0.0021 | 2.06 ± 0.23% |
| BatLiNet | **0.0201 ± 0.0020** | **0.0168 ± 0.0021** | **1.89 ± 0.23%** |

#### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| DLinear | 0.3679 ± 0.0113 | 0.3665 ± 0.0113 | 41.26 ± 1.29% |
| MICN | 0.3951 ± 0.0112 | 0.3462 ± 0.0119 | 40.21 ± 1.36% |
| Severson | 0.3271 ± 0.0000 | 0.3222 ± 0.0000 | 36.06 ± 0.00% |
| Autoformer | 0.3141 ± 0.0018 | 0.3070 ± 0.0019 | 34.12 ± 0.21% |
| LSTM | 0.3131 ± 0.0015 | 0.3059 ± 0.0015 | 34.01 ± 0.17% |
| GRU | 0.3125 ± 0.0012 | 0.3053 ± 0.0012 | 33.94 ± 0.14% |
| BatLiNet | 0.2798 ± 0.0187 | 0.2743 ± 0.0204 | 31.17 ± 2.21% |
| Transformer | 0.2353 ± 0.0500 | 0.1945 ± 0.0423 | 22.55 ± 4.91% |
| MLP | 0.2359 ± 0.0241 | 0.1876 ± 0.0218 | 21.99 ± 2.47% |
| IC2ML | 0.2263 ± 0.0477 | 0.1885 ± 0.0393 | 21.84 ± 4.61% |
| BiGRU | 0.2286 ± 0.0555 | 0.1862 ± 0.0457 | 21.56 ± 5.28% |
| BiLSTM | 0.2120 ± 0.0331 | 0.1859 ± 0.0346 | 21.24 ± 3.94% |
| TimeMixer | 0.1884 ± 0.0124 | 0.1658 ± 0.0099 | 19.02 ± 1.25% |
| CNN | 0.1477 ± 0.0210 | 0.1316 ± 0.0199 | 15.15 ± 2.23% |
| iTransformer | 0.1600 ± 0.0380 | 0.1290 ± 0.0323 | 15.00 ± 3.81% |
| HCNN | 0.1503 ± 0.0200 | 0.1232 ± 0.0151 | 14.48 ± 1.79% |
| CNN-ASTLSTM | 0.1442 ± 0.0389 | 0.1234 ± 0.0259 | 14.25 ± 3.11% |
| PatchTST | **0.1153 ± 0.0092** | **0.0820 ± 0.0039** | **9.60 ± 0.48%** |

#### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| PatchTST | 956.1197 ± 119.0135 | 901.9565 ± 148.3549 | 68.71 ± 11.74% |
| Autoformer | 831.7230 ± 143.1110 | 671.8504 ± 154.9656 | 52.63 ± 12.42% |
| HCNN | 706.9974 ± 228.0960 | 651.1153 ± 256.9010 | 50.24 ± 19.89% |
| CNN-ASTLSTM | 631.9623 ± 111.0138 | 594.9525 ± 103.1116 | 44.88 ± 8.00% |
| GRU | 661.1235 ± 264.1400 | 560.4529 ± 202.1133 | 42.45 ± 15.08% |
| Transformer | 572.7177 ± 172.4603 | 529.9545 ± 186.5720 | 40.43 ± 14.27% |
| DLinear | 499.7833 ± 18.4018 | 464.7457 ± 19.7978 | 34.66 ± 1.57% |
| IC2ML | 583.4046 ± 161.5728 | 446.0064 ± 100.7137 | 33.59 ± 7.12% |
| LSTM | 586.1303 ± 156.0931 | 433.3821 ± 102.3183 | 32.81 ± 6.61% |
| BiGRU | 393.3675 ± 217.7870 | 357.0391 ± 225.6352 | 27.51 ± 16.88% |
| MLP | 388.3049 ± 36.4830 | 322.4055 ± 37.5485 | 25.21 ± 2.98% |
| BiLSTM | 363.8189 ± 85.8202 | 290.4431 ± 69.7022 | 22.17 ± 5.12% |
| MICN | 345.5006 ± 80.7384 | 286.5375 ± 65.4844 | 22.16 ± 4.88% |
| TimeMixer | 309.4445 ± 49.5260 | 251.8677 ± 46.5409 | 19.85 ± 3.79% |
| iTransformer | 289.1286 ± 38.1632 | 237.6853 ± 32.1117 | 18.37 ± 2.09% |
| CNN | 273.3281 ± 54.1416 | 231.7855 ± 48.1701 | 17.69 ± 3.00% |
| BatLiNet | 205.5410 ± 8.6271 | 173.6297 ± 9.4647 | **13.63 ± 0.88%** |
| Severson | **203.2524 ± 0.0000** | **166.7213 ± 0.0000** | 13.95 ± 0.00% |

### HYDRA Maritime Scenario Evaluation

Existing Four-Level checkpoints are evaluated without retraining on [HYDRA](https://doi.org/10.5281/zenodo.13318553). Of 32 cells rated at 3.5 Ah, 32 have usable full charge curves and SOH check-ups; SOH Point uses 174 measured capacity points. Capacity is obtained by amp-hour integration of complete check-up discharges, retaining the dominant check-up current per cell. SOH Trajectory uses 30 cells with at least two check-ups and linearly interpolates between them; RUL uses only 1 cell observed crossing 80% SOH after the first 100 cycles. Each charge segment is resampled to 400 points; history tasks use the first 100 cycles, and trajectory metrics are limited to the fixed 5,000-cycle model output. RUL is expressed in charge-cycle counts rather than equivalent full cycles.

#### SOH Trajectory

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| BatLiNet | 0.1421 ± 0.0027 | 0.1365 ± 0.0026 | 14.30 ± 0.27% |
| Severson | 0.1648 ± 0.0000 | 0.1335 ± 0.0000 | 13.92 ± 0.00% |
| PatchTST | 0.1146 ± 0.0087 | 0.1056 ± 0.0097 | 11.00 ± 1.01% |
| Transformer | 0.1102 ± 0.0054 | 0.1056 ± 0.0059 | 11.03 ± 0.61% |
| CNN-ASTLSTM | 0.1138 ± 0.0103 | 0.1050 ± 0.0089 | 11.00 ± 0.93% |
| HCNN | 0.1111 ± 0.0118 | 0.1017 ± 0.0149 | 10.60 ± 1.55% |
| BiGRU | 0.1069 ± 0.0075 | 0.1014 ± 0.0086 | 10.62 ± 0.90% |
| GRU | 0.1089 ± 0.0133 | 0.1012 ± 0.0159 | 10.59 ± 1.64% |
| CNN | 0.1057 ± 0.0042 | 0.0998 ± 0.0059 | 10.45 ± 0.60% |
| IC2ML | 0.1051 ± 0.0083 | 0.0985 ± 0.0095 | 10.32 ± 0.99% |
| TimeMixer | 0.1058 ± 0.0053 | 0.0975 ± 0.0062 | 10.22 ± 0.65% |
| DLinear | 0.1009 ± 0.0032 | 0.0945 ± 0.0031 | 9.85 ± 0.32% |
| BiLSTM | 0.1016 ± 0.0038 | 0.0932 ± 0.0036 | 9.77 ± 0.38% |
| LSTM | 0.1000 ± 0.0069 | 0.0895 ± 0.0076 | 9.40 ± 0.80% |
| iTransformer | 0.0944 ± 0.0060 | 0.0864 ± 0.0062 | 9.04 ± 0.65% |
| MICN | 0.0912 ± 0.0049 | 0.0824 ± 0.0054 | 8.63 ± 0.55% |
| Autoformer | 0.0893 ± 0.0026 | 0.0791 ± 0.0024 | 8.27 ± 0.25% |
| MLP | **0.0812 ± 0.0037** | **0.0725 ± 0.0034** | **7.59 ± 0.36%** |

#### SOH Point

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| CNN-ASTLSTM | 0.8275 ± 0.0357 | 0.7836 ± 0.0354 | 83.51 ± 3.78% |
| HCNN | 0.7174 ± 0.1494 | 0.6789 ± 0.1400 | 72.34 ± 14.94% |
| BatLiNet | 0.6564 ± 0.0344 | 0.6323 ± 0.0309 | 67.35 ± 3.31% |
| DLinear | 0.5850 ± 0.0153 | 0.5770 ± 0.0153 | 61.54 ± 1.64% |
| MLP | 0.5784 ± 0.0929 | 0.5387 ± 0.0880 | 57.29 ± 9.40% |
| IC2ML | 0.5618 ± 0.1208 | 0.5232 ± 0.1198 | 55.68 ± 12.79% |
| Transformer | 0.4363 ± 0.2265 | 0.4038 ± 0.2215 | 42.94 ± 23.67% |
| iTransformer | 0.3780 ± 0.1383 | 0.3565 ± 0.1323 | 37.89 ± 14.13% |
| Autoformer | 0.3550 ± 0.0019 | 0.3521 ± 0.0019 | 37.51 ± 0.20% |
| LSTM | 0.3540 ± 0.0015 | 0.3511 ± 0.0015 | 37.40 ± 0.16% |
| CNN | 0.3732 ± 0.1183 | 0.3357 ± 0.1327 | 35.68 ± 14.12% |
| GRU | 0.3534 ± 0.0012 | 0.3504 ± 0.0012 | 37.33 ± 0.13% |
| Severson | 0.2967 ± 0.0000 | 0.2772 ± 0.0000 | 29.40 ± 0.00% |
| MICN | 0.3324 ± 0.0123 | 0.2272 ± 0.0093 | 24.12 ± 0.99% |
| TimeMixer | 0.2571 ± 0.0140 | 0.2394 ± 0.0127 | 25.40 ± 1.35% |
| BiGRU | 0.2379 ± 0.1092 | 0.2015 ± 0.1052 | 21.37 ± 11.16% |
| BiLSTM | 0.2263 ± 0.1105 | 0.1790 ± 0.0878 | 19.00 ± 9.34% |
| PatchTST | **0.1801 ± 0.0996** | **0.1644 ± 0.0971** | **17.52 ± 10.30%** |

#### RUL

| Model | RMSE | MAE | MAPE |
|:---:|:---:|:---:|:---:|
| Transformer | 11256.8889 ± 63.8202 | 11256.8424 ± 63.8070 | 96.79 ± 0.55% |
| iTransformer | 11186.8155 ± 185.6912 | 11186.2655 ± 185.4864 | 96.18 ± 1.59% |
| HCNN | 10974.5288 ± 586.0824 | 10969.0061 ± 595.4231 | 94.32 ± 5.12% |
| Severson | 10954.3082 ± 0.0000 | 10954.3049 ± 0.0000 | 94.19 ± 0.00% |
| DLinear | 10825.5397 ± 7.4164 | 10825.5089 ± 7.4184 | 93.08 ± 0.06% |
| GRU | 10743.2915 ± 603.1193 | 10742.4137 ± 603.2586 | 92.37 ± 5.19% |
| BatLiNet | 10631.5975 ± 372.5619 | 10631.2571 ± 372.7626 | 91.41 ± 3.21% |
| CNN-ASTLSTM | 10608.5295 ± 385.5596 | 10608.1436 ± 385.7467 | 91.21 ± 3.32% |
| PatchTST | 10564.9124 ± 350.3449 | 10558.3234 ± 350.6687 | 90.79 ± 3.02% |
| TimeMixer | 10257.9052 ± 390.6204 | 10253.4533 ± 391.8255 | 88.16 ± 3.37% |
| BiGRU | 10215.4907 ± 883.5009 | 10214.3815 ± 884.6413 | 87.83 ± 7.61% |
| IC2ML | 10153.7940 ± 370.4994 | 10153.0909 ± 370.7345 | 87.30 ± 3.19% |
| MLP | 9938.8759 ± 108.3790 | 9934.8873 ± 108.7568 | 85.42 ± 0.94% |
| LSTM | 9909.6945 ± 1077.4993 | 9907.1962 ± 1079.8499 | 85.19 ± 9.29% |
| MICN | 9799.6801 ± 259.1219 | 9795.5370 ± 260.6513 | 84.23 ± 2.24% |
| BiLSTM | 9630.1494 ± 928.8003 | 9627.2979 ± 931.1757 | 82.78 ± 8.01% |
| CNN | 9566.4413 ± 701.6846 | 9560.5382 ± 708.4174 | 82.21 ± 6.09% |
| Autoformer | **9351.1219 ± 158.3003** | **9338.6053 ± 161.6582** | **80.30 ± 1.39%** |

## Installation

    conda create -n BatteryBench python=3.11
    conda activate BatteryBench
    pip install -r requirements.txt

Place raw datasets under <code>data/raw/</code>. Dataset paths and experiment settings are defined in <code>configs/</code>.

## Quick Start

Train and evaluate one experiment:

    python scripts/train.py --domain li_ion --model gru --task rul --seed 1 --gpu 0
    python scripts/evaluate.py --domain li_ion --model gru --task rul --seed 1 --gpu 0

The new baselines use `--model cnn_astlstm` and `--model hcnn`.

Run or resume a complete data split:

    bash run_li_ion.sh
    bash run_calb.sh
    bash run_na_ion.sh
    bash run_zn_ion.sh
    bash run_four_level.sh

Each script covers all tasks, models, and seeds 1–5 for its split. Ordinary models use two slots on GPU 0 and three slots on GPUs 1–3. BatLiNet uses one slot on each of GPUs 0–3. Recovery checks complete checkpoints and evaluation artifacts, so finished experiments are skipped.

## Project Structure

    BatteryBench/
    ├── asset/                  Project assets
    ├── configs/                Default and domain configurations
    ├── data/                   Local raw, processed, and cached data
    ├── results/                Evaluation metrics and predictions
    ├── scripts/                Training, evaluation, and pipeline entry points
    ├── src/
    │   ├── data/               Datasets
    │   ├── evaluate/           Metrics and result writers
    │   ├── models/             Model registry and implementations
    │   ├── preprocess/         Dataset preprocessing
    │   └── train/              Training loops
    ├── tests/                  Regression tests
    ├── requirements.txt
    └── run_<split>.sh          Full benchmark entry points for each split

## Contact and Contributions

Questions, feedback, and dataset contributions are welcome. If you would like to contribute a battery dataset or help extend BatteryBench, please contact [sunyuxiang25@mails.ucas.ac.cn](mailto:sunyuxiang25@mails.ucas.ac.cn).

## Acknowledgement

This repo is constructed based on the following repos:

- [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [microsoft/BatteryML](https://github.com/microsoft/BatteryML)
- [Ruifeng-Tan/BatteryLife](https://github.com/Ruifeng-Tan/BatteryLife)
