# Data

Datasets are **not** stored in this repository (size and licensing). This file
explains where each one comes from and where it must be placed.

```
data/
├── raw/          original data, never modified
│   ├── omnicrack30k/      unzipped OmniCrack30k
│   └── krkcmd/            krkCMd files from Zenodo
├── processed/    data converted for a specific step
└── synthetic/    generated synthetic cracks
```

## OmniCrack30k

- Paper: Benz, C., & Rodehorst, V. (2024). *OmniCrack30k: A Benchmark for Crack
  Segmentation and the Reasonable Effectiveness of Transfer Learning*. CVPR
  Workshops, pp. 3876–3886.
- Code: https://github.com/ben-z-original/omnicrack30k
- Access: the dataset cannot be shared openly; it is requested from the authors
  (see the official README).
- Place the archive at `data/raw/omnicrack30k_server.zip` and unzip it into
  `data/raw/omnicrack30k/`. Expected layout:

```
data/raw/omnicrack30k/
├── images/{training,validation,test}/        RGB / grayscale PNG
├── annotations/{training,validation,test}/   crack masks (crack = 0 / black, background = 255)
└── centerlines/{training,validation,test}/   1-px crack skeletons (crack = 0 / black)
```

Counts: training 22,158 · validation 3,277 · test 4,582 images. The sub-dataset
of each image is the file-name prefix (e.g. `CRACK500_…`). For BCL the letter
after the prefix splits it: `BCL_s` steel (2,036), `BCL_c` concrete/stone
(5,769), `BCL_f` negatives (3,195), matching the counts in Sec. 3.1 of the paper.

### Model weights

Pretrained nnU-Net (5 folds) from the Google Drive link in the official README.
Place the folder at `models/nnUNetTrainer__nnUNetPlans__2d/` (with
`plans.json`, `dataset.json` and `fold_0` … `fold_4/checkpoint_final.pth`).

## krkCMd

- Zenodo: https://zenodo.org/records/14568863 (DOI 10.5281/zenodo.14568863), CC-BY-4.0.
- Paper: Jakubowski, J., Tomczak, K. (2025). Dataset for developing deep learning
  models to assess crack width and self-healing progress in concrete.
  *Sci Data* 12, 165. https://doi.org/10.1038/s41597-025-04485-z
- Place the files in `data/raw/krkcmd/`:

| File | MD5 |
|---|---|
| `krkCMd_images.zip` (38.6 GB) | `3c2b5007779451612bb0b39cc7eb7511` |
| `krkCMd_table.csv` (56 MB) | `310864b5e6628894bda052a89175ea51` |
| `krkCMd_scripts.zip` (273 kB) | `4a42050c28620a7e736854ba3ff03798` |

Pixel size: 3.96875 µm (6400 dpi). `MANwidth` in the table is the operator's
reference width in µm.
