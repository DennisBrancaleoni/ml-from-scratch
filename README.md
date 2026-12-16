# Classificazione del fondo stradale con sensori inerziali (dataset PVS)

Progetto del corso di Machine Learning (3° anno) di Dennis Brancaleoni e Anxhelo Alla.

Pipeline di machine learning end-to-end che riconosce il **tipo di fondo stradale** (asfalto,
pavé, sterrato) dalle vibrazioni misurate da sensori inerziali montati su un'auto, usando il
dataset **PVS – Passive Vehicular Sensors** (Kaggle).

Tutto il codice, i commenti e i risultati sono in un solo notebook:
`notebooks/progetto_pvs.ipynb`, salvato con gli output.

## Struttura

```text
notebooks/progetto_pvs.ipynb   notebook del progetto (sezioni 1–10), salvato con gli output
figures/                       grafici salvati dal notebook (02–11) e figure per la presentazione (00, 01)
data/raw/                      dataset PVS scaricato da Kaggle (non incluso)
data/processed/                tabella delle finestre in formato parquet (creata dal notebook)
requirements.txt               pacchetti e versioni usati
```

Le cartelle `figures/` e `data/processed/` vengono create dalla prima cella di codice del notebook,
se mancano.

## Contenuto del notebook

1. Il dataset
2. Esplorazione dei dati
3. Finestre di 2 s ed estrazione delle feature (216: 12 per ognuno dei 18 canali)
4. Preprocessing (imputer e scaler dentro una `Pipeline`)
5. Train/test split per auto (training auto 1–2, test auto 3) e baseline
6. Modelli e tuning: KNN, MLP e Random Forest con `GridSearchCV` e validazione per registrazione
7. Ensemble: Voting soft
8. Valutazione sull'auto 3, usata una sola volta
9. SHAP e UMAP
10. Discussione

## Setup dell'ambiente

Serve Python 3.12: con Python 3.14 alcune dipendenze (`numba`, usato da `shap` e `umap-learn`)
potrebbero non avere ancora i wheel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Il dataset non è incluso (troppo grande). Si scarica da Kaggle:
https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets

Va messo in `data/raw/`, con una cartella per registrazione chiamata `PVS1` … `PVS9`. Il notebook
usa i file `dataset_gps_mpu_left.csv` e `dataset_labels.csv` di ogni cartella.

## Esecuzione

```bash
source .venv/bin/activate
jupyter lab notebooks/progetto_pvs.ipynb
```

Poi «Restart Kernel and Run All Cells»: l'esecuzione completa richiede circa 3 minuti.
