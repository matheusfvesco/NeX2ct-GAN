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

Run the following commands to create dataset splits inside the `splits/` directory
```bash
python paper-figure-scripts/split_samples.py output/preprocess/GAN-dataset-complete splits synthetic 0.1
```

```bash
python paper-figure-scripts/split_samples.py output/preprocess/GAN-dataset-complete-real splits real 0.1
```

To audit and regenerate patient-level splits from the versioned references with reproducible, stratified quotas while treating the X2CT lists as fixed references, run:

```bash
python paper-figure-scripts/split_samples.py audit \
    --reference-dir splits \
    --output-dir splits/reprocessed \
    --report reports/split-audit.md \
    --conflicts reports/split-conflicts.json
```

This preserves the real-X-ray/no-real-X-ray test quotas and leaves all eight reference lists unchanged. To also reproduce the original seed-42 attempt in the audit JSON, provide both `--real-root` and `--derived-root` pointing to the corresponding HDF5 inventories.
The output directory must be empty; use a new destination for each subsequent audit run.
