# harpia
Codes for the Harpia XR-CT project

## Folder structure

Your folder should look like this:

```
harpia
├── data # all folders should contain folders named after patient id, inside the ones listed here
│   ├── LIDC-IDRI # should contain directories for each patient id
│   ├── MIDRC-RICORD-1A
|   ├── MIDRC-RICORD-1C 
│   └── xrays-view-annotation.json # json file with x-ray view annotations used in preprocess
├── lib
│   ├── data
│   ├── dicom
│   ├── io
│   ├── model
│   ├── process
│   └── utils
├── models # folder where the models should be stored
│   ├── classification
│   └── gan
├── output # folder where outputs will be saved
│   └── preprocess
│       └── GAN-dataset # processed dataset
```

Ensure all of the datasets are properly downloaded from TCIA. Inside each dataset folder, there should be directories named after the patient ids (e.g., `data/LIDC-IDRI/LIDC-IDRI-0001`, `data/MIDRC-RICORD-1A/MIDRC-RICORD-1A-419639-000082`).

Download the model checkpoints and place them under `models/gan/best.pt`

## Instalation

We recommend that you start from the `nvcr.io/nvidia/pytorch:23.07-py3` container image, or use the .devcontainer. For this, ensure that you have docker and the nvidia container toolkit installed on your machine.

Then use
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data preprocessing

#### 1.0. (optional) Checking x-ray annotations or annotating them 

Some datasets don't have annotations for the x-ray views. You can either check the annotations provided with the repository (`data/xrays-view-annotation.json`) or manually annotate them.

To check the annotations, use:
```bash
python manually-annotate-xray-views.py --datasets "gan_dataset" --root "data" --savepath "output/temporary-files/xrays-manual-annotation" --check
```
This will save jpeg thumbnails of the views inside the specified savepath using the already provided json file. You can inspect the folders `frontal` and `lateral` and check if the views are correctly annotated.

To annotate, use:
```bash
python manually-annotate-xray-views.py --datasets "gan_dataset" --root "data" --savepath "output/temporary-files/xrays-manual-annotation"
```

This will create 2 folders inside the savepath: `frontal` and `lateral`. Inside each folder, jpeg thumbnails of the x-ray views will be created using the existent annotation in the tags. Alongside the folders, thumbnails of the views without annotations will be created. Simply drag the thumbnails to their correct folder. Then run:
```bash
python generate-xray-annotations.py
```
This should create a json file inside the data folder with all the annotations for each x-ray view in the dataset.

#### 1.1. Dataset Preparation

To preprocess the dataset, run
```bash
python preprocess.py
```

This processes the complete dataset and creates HDF5 files under `output/preprocess/GAN-dataset-complete-clipped-shifted/`, following the structure `patient_id/ct_xray_data.h5`. Run-level audit files are written to `output/preprocess/audit/`; `raw_data_summary.csv` and `filtered_data_summary.csv` are written to `output/preprocess/`.

To run a deterministic diagnostic subset instead, use:
```bash
python preprocess.py --subset 5
```

`X` is the maximum number of patients selected per source collection (default: 3 when `--subset` is given without a number), not the total number of patients. Each run creates a new timestamped directory under `output/preprocess/subset/`, containing `GAN-dataset/`, `audit/`, `logs/`, and the two summary CSV files. Subset selection uses seed 42; rerunning with the same inputs and `X` selects the same patients, but writes to a new run directory.

#### 1.2. Dataset patching

To create the real data only version of the dataset, run
```bash
python paper-figure-scripts/patch_dataset.py output/preprocess/GAN-dataset-complete-clipped-shifted output/preprocess/GAN-dataset-complete-real
```

This should create a new version of the dataset located at `output/preprocess/GAN-dataset-complete-real`.

#### 1.3. (optional) Dataset preview

To preview the datasets, use the following commands:

```bash
python3 paper-figure-scripts/preview-processed-dataset.py \
    output/preprocess/GAN-dataset-complete \
    output/preview/data/GAN-dataset-complete
```
This should create jpeg visualizations of the complete dataset

Run
```bash
python3 paper-figure-scripts/preview-processed-dataset.py \
    output/preprocess/GAN-dataset-complete-real \
    output/preview/data/GAN-dataset-complete-real
```
To preview the patched dataset inside the directory `output/preview/data/GAN-dataset-complete-real`

#### 1.4. Dataset splitting

After the processed real and derived inventories are available, generate the reviewed splits with:

```bash
python paper-figure-scripts/split_samples.py generate \
    --real-root output/preprocess/GAN-dataset-complete-clipped-shifted-real \
    --derived-root output/preprocess/GAN-dataset-complete-clipped-shifted \
    --x2ct-reference-dir splits \
    --output-dir splits \
    --report reports/lidc-split-audit.md \
    --conflicts reports/lidc-split-conflicts.json
```

The command reconstructs the corrected internal division from the HDF5 folder-name inventories, then applies the LIDC-IDRI cohort revision. It does not need pre-existing internal split files. The official X2CT lists are fixed inputs and remain byte-identical. The five excluded IDs are included logically during historical reconstruction, so their HDF5 files are not required. They are excluded from all six final internal lists. No HDF5 conversion is needed; use the revised lists to select samples. The audit records counts, exclusions and promotions.
