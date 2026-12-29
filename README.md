# small-command-parser

Code, data and results for a study of how small a language model can be and still turn shopping commands into JSON.

`grb fourteen bf brskt pls` becomes `{"action": "add", "product": "beef brisket", "quantity": 14}`

We compare model size, distillation (learning from the answers or probabilities of larger models), quantization and a product list.

- **Models:** Qwen3.5 9B, 2B and 0.8B, Gemma 3 270M; Qwen4 35B as a second teacher
- **Dataset:** synthetic, in English
- **Training data:** 9,600 commands about 250 products, each in four versions: clean, misspelled, conversational and self-correcting
- **Main test:** 1,200 commands about 176 new products, in the same four versions. The sentences are new too: the clean commands follow 269 templates, the training data has 31, and none is in both.
  So a lower score than on familiar products can come from the products, from the wording or from both
- **Second test:** 596 commands about familiar products
- **Formats:** 16-bit, Q8_0, Q4_K_M, IQ3_XXS, and IQ2_M for the 9B, all run with llama.cpp

**Start with [`results/summary.md`](results/summary.md)** for the results. [`docs/rules.md`](docs/rules.md) says which comparisons were fixed before the scores were seen and which came later.

## Folders

| Folder | Content |
|---|---|
| `data/raw/` | `train.csv` (9,600 commands), `validation.csv` (1,200) and `test.csv` (1,200), with checksums |
| `data/` | the two halves of the validation data (`splits.json`), the 25 tuning products, 1,000 extra product names |
| `prompts/` | `few_shot.txt` for models that are only prompted, `minimal.txt` for trained models |
| `configs/` | settings of every training run |
| `src/` | training, scoring, statistics, reports and figures |
| `jobs/` | PBS job scripts for the cluster |
| `tests/` | tests of the code |
| `environments/` | exact package versions |
| `results/` | all saved answers, scores and reports |

## Results

| Path in `results/` | Content |
|---|---|
| `summary.md` | all main results with figures |
| `paper_tables.md`, `paper/` | tables and figures of the paper |
| `main.md`, `more_seeds.md`, `sensitivity.md` | 16-bit models: main comparisons, five more seeds, a check added later |
| `sizes.md`, `speed.md` | accuracy against file size, speed on a CPU |
| `copied.md` | the lenient score, which also accepts misspellings copied from the command |
| `product_list.md`, `missing_products.md` | a product list added to the models |
| `prompted_list.md` | the product list with models that were only prompted |
| `simple_method.json` | scores and answers of a parser without a language model |
| `tuning.md`, `qwen4_decision.md` | choice of settings, choice of the second teacher |
| `<model>-<target>-s<seed>/` | a training run: settings, losses, answers on validation data |
| `check-<run>-<split>/` | answers of a trained or compressed model on `test`, `val_a`, `val_b` or `tune` |
| `baseline-<model>-few_shot-<split>/` | answers of a model that was only prompted |
| `teacher-<model>-few_shot-train/` | answers to the training commands, used to train students without labels |
| `tune-…/` | runs for choosing settings |
| `speed/` | time of every request on the CPU |

What a student learned from is called its target: `A` labels, `B` labels and the probabilities of five trained 9B teachers, `C` answers of the prompted 9B, `D` answers of the prompted Qwen4,
`lora` labels with LoRA. The teachers are `teacher-9b-lora-lr2e-5-s42` to `s44`.

A folder with answers holds `outputs.jsonl.gz` (every answer), `metrics.json` (scores) and `run.json` (settings). Names of machines and internal code versions were removed from the `.json` files.

## Check the results without a GPU

Needs Python 3.12 or newer. The first command installs four packages. The second takes about 10 minutes on a PC with 12 processor threads.

```bash
pip install -r environments/analysis.txt
python src/reproduce.py    # scores all saved answers again, makes all reports again and compares them with the saved ones
python -m pytest -q        # tests of the code; those that need PyTorch are left out if it is not installed
```

`python src/check_dataset.py` checks the labels of all 12,000 commands and needs no packages. The parser without a language model needs `environments/simple_method.txt` and runs with `python src/simple_method.py final`.

One report at a time, for example `python src/sizes.py`. The figures are drawn by `python src/figure.py` and `python src/summary.py`.

For the paper: `python src/paper_tables.py` prints its result tables and some counts from its text, and `python src/paper_figures.py` draws its four figures. They look the same as in the paper if the font
Arial is installed.

## Run the experiments again

The job scripts are written for a PBS cluster with NVIDIA A100 40 GB GPUs. Every job uses one GPU. On another system, change the `module` lines in `jobs/`. All commands run from the main folder.

1. Create a Python 3.12 environment in `envs/distill` from `environments/train.txt`. The CUDA build of PyTorch comes from `https://download.pytorch.org/whl/cu126`.
2. Build llama.cpp b13638 and download the models: `mkdir -p logs && qsub jobs/setup.pbs`. The Gemma model needs an accepted licence on Hugging Face.
3. Submit the jobs in this order. Jobs do not overwrite finished runs, so move the saved `results/` folder away first. Keep the files in `configs/`.

```bash
qsub -v MODELS=Qwen/Qwen3.5-9B+Qwen/Qwen3.5-2B+Qwen/Qwen3.5-0.8B+google/gemma-3-270m-it,SPLIT=val_a+tune jobs/eval.pbs
qsub jobs/qwen4.pbs                                               # makes the 4-bit Qwen4 and decides whether it joins
qsub -v RUN=teacher-9b-lora-lr2e-5-s42 jobs/train.pbs             # one training run; the same for every file in configs/
qsub -v TEACHER=five-teacher-1,SPLITS=train_group1 jobs/teacher.pbs    # probabilities of a trained teacher; the same for 2 to 5
qsub -v NAME=Qwen4-35B-A3B-Q4_K_M,GGUF=Qwen4-35B-A3B-Q4_K_M.gguf,TOKENIZER=<folder> jobs/answers.pbs
qsub -v RUNS=2b-A-s42+0.8b-A-s42,SPLIT=val_b+test jobs/check.pbs       # refused until all main runs are finished
qsub -v RUNS=2b-A-s42+0.8b-A-s42,SPLIT=val_b+test jobs/quantize.pbs    # compressed versions
qsub -v RUNS=2b-A-s42+0.8b-A-s42,SPLIT=test,OUT=results/speed jobs/speed.pbs
```

The probabilities of the five teachers are joined with `src/teacher.py --join`. The usage is at the top of every file in `src/` and `jobs/`.

| Model | Revision on Hugging Face |
|---|---|
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Qwen/Qwen3.5-0.8B | `2fc06364715b967f1860aea9cf38778875588b17` |
| google/gemma-3-270m-it | `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` |
| Qwen/Qwen4-35B-A3B | `849378c8db0d4537b7c6731738147378729d8920` |

Trained models and the saved probabilities of the teachers are not included because of their size (more than 500 GB).

## Scoring

An answer is correct only if action, product and quantity all match. Letter case and extra spaces are ignored. Text around the JSON, missing keys and extra keys count as wrong. The rules
are in `src/scoring.py`. The share of correct answers is the exact match rate (EMR), called the strict score where both scores are shown.

The lenient EMR also accepts a misspelled product name on a misspelled command, if it was copied whole from the command and action and quantity are
correct. It was added after the strict scores were seen, and it decides no comparison (`src/copied.py`).

## Licence

The code is under the MIT licence (see `LICENSE`). The models keep the licences of their authors.
