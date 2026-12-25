# A data-driven harness for perovskite solar cell design and property prediction

Code for the paper *A data-driven harness for perovskite solar cell design and property prediction based on
large language models* (Yu Yao, Jiayi Dong, Sulin Zhang, Shuiwang Ji, Ju Li).

The harness turns the experimental perovskite solar cell (PSC) literature into structured, reliability-assessed
device records, and uses those records for structure–property analysis and property prediction:

1. **Literature to data.** An annotator agent reads a paper (main text and supporting information) and writes one
   record of its best-performing device in a shared 97-field schema. Two judge agents verify every field against the
   paper. Their verdicts give accuracy, precision, recall and F1 for each of the seven field categories.
2. **Data to models.** Category reliability decides which fields enter the analysis. Power conversion efficiency (PCE)
   is then predicted from 18 expert descriptors for devices that share an SnO2 electron-transport layer and a
   Spiro-OMeTAD hole-transport layer.

## Layout

| Methods section | Module |
|---|---|
| Extraction task; device schema and value conventions | `harness/schema.py`, `harness/corpus.py` |
| Annotator agent | `harness/annotator.py`, `harness/prompts.py`, `harness/llm.py` |
| Field-wise judge agents | `harness/judge.py`, `harness/prompts.py` |
| Extraction reliability evaluation | `harness/metrics.py`, `harness/pipeline.py` |
| Reliability-guided structure–property analysis | `harness/analysis.py` |
| PCE prediction and feature importance | `harness/descriptors.py`, `harness/prediction.py`, `harness/dataset.py` |

`harness/cli.py` exposes each stage as a command, and `tests/` covers all of them without network access.

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

The `annotate` and `judge` commands call the OpenAI API and read the key from `OPENAI_API_KEY`. The `score`,
`analyze` and `predict` commands run offline.

## Usage

### 1. Build and verify a database from papers

Put the papers in a corpus directory, one sub-directory per paper, as plain text or Markdown. Files whose name starts
with `si` or `supp` are read as supporting information, the others as main text:

```
papers/
  10.1002_adfm.202010603/
    main.txt
    si.txt
```

```
python -m harness annotate --papers papers --out out/records.jsonl --workers 8
python -m harness judge    --papers papers --records out/records.jsonl --out out/verdicts.jsonl --workers 8
python -m harness score    --records out/records.jsonl --verdicts out/verdicts.jsonl --out out/reliability.csv
```

`annotate` uses `gpt-5-mini`; `judge` runs `gpt-5-mini` and `o3`. Both commands append one line per finished paper,
so an interrupted run continues where it stopped. `score` prints the reliability table: mean and standard deviation
over the judges of accuracy, precision, recall and F1, overall and per category.

### 2. Analyse and model the database

The database of 10,258 device records is available at
<https://huggingface.co/datasets/jiayijdong/PerovskiteNet> (`device_records.parquet`, `device_records.jsonl.gz`).
Both commands below also accept a `records.jsonl` written by `annotate`.

```
python -m harness analyze --data device_records.parquet --out-dir out/analysis
python -m harness predict --data device_records.parquet --out-dir out/prediction --n-jobs 8
```

`analyze` drops the least reliable category (stability), derives the device properties from the remaining fields and
writes them with summary tables as CSV. Pass `--reliability out/reliability.csv` to use your own reliability table
instead of the published category accuracies.

`predict` selects the SnO2/Spiro-OMeTAD devices, builds the 18 descriptors and runs five-fold cross-validation with
a grid search inside every training fold, for eight regressors (Gradient Boosting, XGBoost, LightGBM, Random Forest,
Extra Trees, Decision Tree, AdaBoost, k-NN) and six classifiers of PCE > 20 % (Random Forest, LightGBM, XGBoost,
Gradient Boosting, Extra Trees, Decision Tree). It writes

- `regression_metrics.csv`: R², MAE and RMSE, mean and standard deviation over folds;
- `regression_predictions.csv`: out-of-fold predicted and reported PCE;
- `classification_metrics.csv` and `classification_roc.csv`: AUC and the ROC curve, mean and standard deviation over folds;
- `*_feature_importance.csv`: importance of each descriptor, gain-based for boosted models and impurity-based for
  bagging ensembles and single trees;
- `*_best_params.json` and `summary.json`.

### As a library

```python
from harness.annotator import Annotator
from harness.corpus import load_paper
from harness.judge import Judge
from harness.llm import OpenAIChatModel

paper = load_paper("papers/10.1002_adfm.202010603")
record = Annotator(OpenAIChatModel("gpt-5-mini")).annotate(paper)
verdicts = Judge(OpenAIChatModel("o3")).judge(paper, record)
```

Any object with a `name` and a `complete_json(system, user)` method can replace `OpenAIChatModel`.

## Implementation notes

The paper fixes the protocol; the points below are the concrete choices this implementation makes where the protocol
leaves room.

- **Field definitions.** The field names and the seven categories are those of the paper. The one-line definition of
  each field, and the assignment of the layer fields to *device stack*, *material synthesis* and *device fabrication*,
  are written in `harness/schema.py` and can be edited there; annotator and judges always share them.
- **Verdicts and metrics.** A judge labels each field `correct` or `incorrect`. A filled field judged correct is a
  true positive and one judged incorrect a false positive; a `Null` field judged incorrect (the paper reports the
  value) is a false negative and one judged correct a true negative. Counts are pooled over records and fields of a
  category, and the standard deviation over judges is the population standard deviation.
- **Subset.** A device belongs to the SnO2/Spiro-OMeTAD subset if SnO2 occurs in its electron-transport stack and its
  hole-transport stack is Spiro-OMeTAD alone (any spelling). On the released database this selects 2,445 devices.
- **Target.** PCE is the reverse-scan value, or the forward-scan value when no reverse-scan value is reported.
- **Modelled devices.** Devices without a reported PCE cannot be scored and are left out of model fitting. So are
  devices with a reported PCE above 27 %, the single-junction record under one-sun illumination: in the released
  database these are measurements under indoor LED light, which are not comparable with one-sun efficiencies. Of
  the 2,445 devices, 2,316 are modelled. `--max-pce` changes the bound (`--max-pce inf` keeps every device).
- **Preprocessing.** Categorical descriptors are one-hot encoded; missing continuous values are imputed with the
  median and missing binary values with the most frequent value; continuous descriptors are standardized for k-NN.
  All of this is fitted on training folds only.
- **Hyperparameters.** The grids are listed in `harness/prediction.py`.
- **Inputs.** Papers are read as text; converting PDFs to text is outside this repository.

## Tests

```
python -m pytest tests
```

## Citation

```bibtex
@article{yao2026harness,
  title  = {A data-driven harness for perovskite solar cell design and property prediction based on large language models},
  author = {Yao, Yu and Dong, Jiayi and Zhang, Sulin and Ji, Shuiwang and Li, Ju},
  year   = {2026}
}
```

## License

MIT. See `LICENSE`.
