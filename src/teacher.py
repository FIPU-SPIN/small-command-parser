"""Store a teacher's probabilities for the correct answers (forward pass only, nothing is generated).

python src/teacher.py --model models/<teacher> --split train --out teacher_cache/<teacher>-train.safetensors
python src/teacher.py --join <file of teacher 1> <file of teacher 2> ... --split train --out teacher_cache/<name>-train.safetensors
"""
import argparse
import json
from pathlib import Path

import torch

from data import FIVE_GROUPS, ROOT, TIERS, answer_text, load_split, training_example, truth
from kd import ProbCache, mean_entropy, read_metadata, save_cache, vocabulary_hash
from train import answer_logits, collate


def top_logprobs(model, batch, k):
    logits, _ = answer_logits(model, batch)
    top = logits.log_softmax(-1).topk(k)
    return top.indices, top.values


def join_teachers(paths, split, out, root=ROOT):
    """One file for a whole split from teachers that each labelled products they were not trained on."""
    if Path(out).exists():
        raise FileExistsError(out)
    where, caches, infos = {}, [ProbCache(p) for p in paths], [read_metadata(p) for p in paths]
    if len({i["vocabulary"] for i in infos}) != 1:
        raise ValueError("these teachers have different vocabularies")
    labelled = [r["id"] for i in infos for r in load_split(i["split"])]
    if sorted(labelled) != sorted(r["id"] for r in load_split(split)):
        raise ValueError(f"these files do not label every command of {split} exactly once")
    for n, info in enumerate(infos):
        summary = Path(root) / "results" / Path(info["model"]).name / "summary.json"
        learned = json.loads(summary.read_text(encoding="utf-8"))["settings"]["train_split"]
        rows = load_split(info["split"])
        if {truth(r)["product"].lower() for r in rows} & {truth(r)["product"].lower() for r in load_split(learned)}:
            raise ValueError(f"{info['model']} was trained on {learned}, so it cannot label {info['split']}")
        if len(caches[n].lengths) != len(rows) * len(TIERS):
            raise ValueError(f"{paths[n]} does not cover {info['split']}")
        where.update({r["id"]: (n, i * len(TIERS)) for i, r in enumerate(rows)})
    ids, logprobs, lengths = [], [], []
    for row in load_split(split):
        n, first = where[row["id"]]
        examples = range(first, first + len(TIERS))
        part = caches[n].get(examples)
        ids.append(part[0])
        logprobs.append(part[1])
        lengths += [caches[n].lengths[i] for i in examples]
    save_cache(out, torch.cat(ids), torch.cat(logprobs), lengths,
               {**infos[0], "split": split, "model": "+".join(i["model"] for i in infos)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--join", nargs="+", type=Path, help="files of teachers that each labelled a part of the split")
    p.add_argument("--split", choices=["train", "val_a", "tune_train", "tune", "train_1", "train_2", "tune_train_1", "tune_train_2",
                                       *FIVE_GROUPS],
                   required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if bool(a.model) == bool(a.join):
        p.error("give either --model or --join")
    if a.join:
        join_teachers(a.join, a.split, a.out)
        print(f"RESULT {a.out} examples={len(ProbCache(a.out).lengths)} mean_entropy={mean_entropy(ProbCache(a.out)):.5f}")
        return
    if a.out.exists():
        raise FileExistsError(a.out)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    examples = [training_example(tok, "minimal", r[t], answer_text(truth(r))) for r in load_split(a.split) for t in TIERS]
    ids, logprobs = [], []
    with torch.no_grad():
        for i in range(0, len(examples), a.batch):
            batch = {k: v.cuda() for k, v in collate(examples[i:i + a.batch], tok.pad_token_id or 0).items()}
            top = top_logprobs(model, batch, a.k)
            ids.append(top[0].cpu())
            logprobs.append(top[1].cpu())
    save_cache(a.out, torch.cat(ids), torch.cat(logprobs), [len(e.answer_ids) for e in examples],
               {"vocabulary": vocabulary_hash(tok), "model": a.model, "split": a.split, "prompt": "minimal", "k": a.k})
    print(f"RESULT {a.out} examples={len(examples)} mean_entropy={mean_entropy(ProbCache(a.out)):.5f}")


if __name__ == "__main__":
    main()
