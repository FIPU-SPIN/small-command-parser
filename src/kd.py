"""Learning from a teacher's stored token probabilities."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def kd_loss(student_logits, ids, logprobs, temperature):
    """KL(teacher || student) x T^2, averaged over answer tokens.

    The teacher is renormalised over its stored tokens. The student uses its full vocabulary, so probability it puts
    on tokens the teacher found unlikely counts against it.
    """
    teacher = (logprobs / temperature).log_softmax(-1)
    student = (student_logits / temperature).log_softmax(-1).gather(1, ids)
    return (teacher.exp() * (teacher - student)).sum(-1).mean() * temperature ** 2


def vocabulary_hash(tok):
    return hashlib.sha256(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest()


def save_cache(path, ids, logprobs, lengths, metadata):
    """ids and logprobs are [answer tokens, k], in example order. lengths = answer tokens per example."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tensors = {"ids": ids.to(torch.int32).contiguous(), "logprobs": logprobs.to(torch.float16).contiguous(),
               "lengths": torch.tensor(lengths, dtype=torch.int64)}
    save_file(tensors, path, metadata={k: str(v) for k, v in metadata.items()})


def read_metadata(path):
    with safe_open(path, "pt") as f:
        return f.metadata()


def check_cache(path, model):
    """Refuse probabilities that were made with another vocabulary."""
    from transformers import AutoTokenizer
    if read_metadata(path)["vocabulary"] != vocabulary_hash(AutoTokenizer.from_pretrained(model)):
        raise ValueError(f"{path} was made with a different tokenizer than {model}")


class ProbCache:
    def __init__(self, path):
        with safe_open(path, "pt") as f:
            self.ids, self.logprobs = f.get_tensor("ids").long(), f.get_tensor("logprobs").float()
            self.lengths = f.get_tensor("lengths").tolist()
        self.starts = [0]
        for n in self.lengths:
            self.starts.append(self.starts[-1] + n)

    def get(self, examples):
        """Stored tokens of these examples, one after the other: the order answer_logits uses."""
        rows = [slice(self.starts[i], self.starts[i + 1]) for i in examples]
        return torch.cat([self.ids[r] for r in rows]), torch.cat([self.logprobs[r] for r in rows])

    def check_lengths(self, lengths):
        """The first examples of the cache must have exactly these answer lengths."""
        if self.lengths[:len(lengths)] != list(lengths):
            raise ValueError("stored probabilities do not match the training examples")


def mean_entropy(cache):
    """Average uncertainty per answer token, in nats, over the stored tokens."""
    logp = cache.logprobs.log_softmax(-1)
    return float(-(logp.exp() * logp).sum(-1).mean())
