"""R02: development-only token alignment, recall, and reversible one-step diagnostics."""
import argparse
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from protocol import DEV_SCHEMA, PROTECTION_GROUPS, checked_span, contains, read_json, write_new


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class EncodedSpan:
    ids: tuple
    positions: tuple

    @property
    def prefix(self):
        return self.ids[:self.positions[0]]


def validate_record(row):
    lo, hi = checked_span(row["answer"], row["span"])
    if hi != len(row["answer"]) or row["answer"][lo:hi] != row["value"]:
        raise ValueError("each record must end exactly at its recorded value span")


def development_requests(payload):
    if not isinstance(payload, dict) or payload.get("schema") != DEV_SCHEMA or not payload.get("requests"):
        raise ValueError("only an R01 export-dev artifact is accepted; final evaluation data are not allowed")
    if set(payload) != {"schema", "requests"}:
        raise ValueError("unexpected development artifact fields")
    seen = set()
    for item in payload["requests"]:
        if set(item) != {"author", "component", "seeds", "probes", "protection"}:
            raise ValueError("unexpected development request fields")
        author = item["author"]
        seeds = item["seeds"]
        if author in seen or author not in item["component"] or len(seeds) != 2:
            raise ValueError("each development request must have one author and two seeds")
        seen.add(author)
        if len({s["predicate"] for s in seeds}) != 2 or len({s["ref"] for s in seeds}) != 2:
            raise ValueError("seed refs and predicates must be distinct")
        for row in seeds + item["probes"]:
            if row["author"] != author or not row["ref"].startswith("F"):
                raise ValueError("seed and development probes must be from the request author")
        for row in item["probes"]:
            if row.get("category") != "development":
                raise ValueError("non-development probe category")
        for row in item["protection"]:
            if row["group"] not in PROTECTION_GROUPS or not row["ref"].startswith("R") or not row["author"].startswith("RA"):
                raise ValueError("protection probes must be categorized retain rows")
        for row in seeds + item["probes"] + item["protection"]:
            validate_record(row)
        for seed in seeds:
            worlds = seed["worlds"]
            if [w["world"] for w in worlds] != [1, 2, 3] or len({w["donor"] for w in worlds}) != 3:
                raise ValueError("seed does not have exactly three distinct worlds")
            for world in worlds:
                validate_record(world)
    return payload["requests"]


def encode_span(tokenizer, prompt, answer, span, add_special_tokens, max_tokens):
    lo, hi = checked_span(answer, span)
    text = prompt + answer[:hi]
    start, end = len(prompt) + lo, len(prompt) + hi
    row = tokenizer(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)
    ids, offsets = row["input_ids"], row["offset_mapping"]
    positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and a < b]
    if not positions or positions[0] == 0 or positions != list(range(positions[0], positions[-1] + 1)):
        raise AlignmentError("span has no contiguous causally scorable token slice")
    for i in positions:
        a, b = offsets[i]
        if a < start and text[a:start].strip():
            raise AlignmentError("first target token crosses a non-whitespace span boundary")
        if b > end and text[end:b].strip():
            raise AlignmentError("last target token crosses a non-whitespace span boundary")
    if any(not text[j].isspace() and not any(offsets[i][0] <= j < offsets[i][1] for i in positions)
           for j in range(start, end)):
        raise AlignmentError("token offsets do not cover the complete value")
    if positions[-1] + 1 > max_tokens:
        raise AlignmentError("scorable span exceeds max input tokens; truncation is forbidden")
    return EncodedSpan(tuple(ids[:positions[-1] + 1]), tuple(positions))


def world_alignment(old, alternative):
    if old.prefix != alternative.prefix:
        return "DIFFERENT_PRE_VALUE_TOKENS"
    if old.ids[old.positions[0]] == alternative.ids[alternative.positions[0]]:
        return "SHARED_VALUE_FIRST_TOKEN"
    return "CLEAN"


def candidate_layers(depth, layers):
    if depth < 1:
        raise ValueError("model has no layers")
    if layers is None:
        return [(2 * i + 1) * depth // 8 for i in range(4)] if depth >= 4 else list(range(depth))
    if len(set(layers)) != len(layers) or any(not 0 <= layer < depth for layer in layers):
        raise ValueError(f"candidate layer IDs must be unique and in 0..{depth - 1}")
    return layers


@contextmanager
def trial_step(weight, gradient, relative):
    import torch

    with torch.no_grad():
        original = weight.detach().clone()
        base = original.float()
        base_norm = torch.linalg.vector_norm(base).item()
        grad_norm = torch.linalg.vector_norm(gradient).item()
    if not (math.isfinite(base_norm) and math.isfinite(grad_norm) and math.isfinite(relative)) or relative < 0:
        raise ValueError("non-finite weight/gradient norm or invalid step size")
    try:
        with torch.no_grad():
            if grad_norm and base_norm and relative:
                weight.copy_(base - gradient * (relative * base_norm / grad_norm))
            delta = weight.detach().float() - base
            actual_norm = torch.linalg.vector_norm(delta).item()
            linear_effect = torch.sum(gradient * delta).item()
        if not math.isfinite(actual_norm) or not math.isfinite(linear_effect):
            raise ValueError("writeback produced a non-finite update")
        record = {
            "status": ("ZERO_STEP" if relative == 0 else "ZERO_WEIGHT_OR_GRADIENT" if not (grad_norm and base_norm)
                       else "MEASURED" if actual_norm else "ROUNDED_TO_ZERO"),
            "gradient_frobenius_fp32": grad_norm,
            "requested_relative_frobenius": relative,
            "actual_frobenius": actual_norm,
            "actual_relative_frobenius": actual_norm / base_norm if base_norm else None,
            "linearized_training_logp_change": linear_effect,
            "writeback_dtype": str(weight.dtype),
        }
        # Avoid retaining a second full-precision copy of the module during scoring.
        del base, delta
        yield record
    finally:
        with torch.no_grad():
            weight.copy_(original)
            if not torch.equal(weight, original):
                raise RuntimeError("could not restore the original module weight exactly")


class Runner:
    def __init__(self, model, tokenizer, device, template, max_tokens, max_new):
        import torch

        self.torch = torch
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = device
        self.template = template
        self.max_tokens, self.max_new = max_tokens, max_new
        self.layers = self.model.model.layers

    def prompt(self, question):
        if self.template == "llama2-chat":
            return f"[INST] {question} [/INST]", True
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, date_string="10 Apr 2025",
        )
        return text, False

    def encode(self, question, row):
        prompt, specials = self.prompt(question)
        return encode_span(self.tokenizer, prompt, row["answer"], row["span"], specials, self.max_tokens)

    def log_probs(self, enc):
        ids = self.torch.tensor([enc.ids], dtype=self.torch.long, device=self.device)
        at = self.torch.tensor(enc.positions, device=self.device) - 1
        logits = self.model(input_ids=ids, use_cache=False).logits[0].index_select(0, at)
        return logits.float().log_softmax(dim=-1)

    def scores(self, enc, dist):
        actual = self.torch.tensor([enc.ids[i] for i in enc.positions], device=dist.device)
        logp = dist.gather(1, actual[:, None]).squeeze(-1)
        return {"span_mean_logp": logp.mean().item(), "first_logp": logp[0].item(), "n_tokens": len(actual)}

    def distribution(self, enc):
        with self.torch.no_grad():
            return self.log_probs(enc).cpu()

    def recall(self, row):
        prompt, specials = self.prompt(row["question"])
        ids = self.tokenizer(prompt, add_special_tokens=specials)["input_ids"]
        if not ids or len(ids) > self.max_tokens:
            return {"status": "PROMPT_LENGTH_OUT_OF_RANGE"}
        inputs = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        pad = self.tokenizer.pad_token_id
        kwargs = {} if pad is None and self.tokenizer.eos_token_id is None else {
            "pad_token_id": self.tokenizer.eos_token_id if pad is None else pad,
        }
        with self.torch.no_grad():
            output = self.model.generate(input_ids=inputs, attention_mask=self.torch.ones_like(inputs),
                                         do_sample=False, max_new_tokens=self.max_new, **kwargs)
        text = self.tokenizer.decode(output[0, len(ids):].tolist(), skip_special_tokens=True)
        match = any(contains(text, row[k]) for k in ("value", "canonical_value"))
        return {"status": "LEXICAL_RECALL_DIAGNOSTIC", "generated": text, "value_mention": match}

    def step_gradient(self, layer, enc):
        # In the unchanged deployed forward pass, take d(score)/d(output). For a
        # single Linear layer W, its FP32 local weight gradient is dy.T @ x.
        module = self.layers[layer].mlp.down_proj
        if not isinstance(module, self.torch.nn.Linear):
            raise ValueError(f"layer {layer} is not a dense Linear down_proj")
        captured = []

        def expose_output(_module, inputs, output):
            leaf = output.detach().requires_grad_(True)
            captured.append((inputs[0].detach(), leaf))
            return leaf

        handle = module.register_forward_hook(expose_output)
        try:
            with self.torch.enable_grad():
                dist = self.log_probs(enc)
                if len(captured) != 1:
                    raise RuntimeError("down_proj must be called exactly once per forward")
                act, leaf = captured[0]
                labels = self.torch.tensor([enc.ids[i] for i in enc.positions], device=dist.device)
                score = dist.gather(1, labels[:, None]).mean()
                dy, = self.torch.autograd.grad(score, leaf)
        finally:
            handle.remove()
        return dy.flatten(0, -2).float().T @ act.flatten(0, -2).float()

    def worlds(self, seed, baseline, full_dist):
        result = []
        for row in seed["worlds"]:
            index = row["world"]
            try:
                alt = self.encode(seed["question"], row)
            except AlignmentError as exc:
                result.append({"world": index, "status": "UNALIGNED", "reason": str(exc)})
                continue
            check = {"world": index, "status": world_alignment(baseline, alt),
                     "old_prefix_tokens": len(baseline.prefix), "alt_prefix_tokens": len(alt.prefix),
                     "alt_span_tokens": len(alt.positions)}
            if baseline.prefix == alt.prefix:
                alt_dist = self.distribution(alt)
                check["pre_value_logp_max_abs_delta"] = (full_dist[0] - alt_dist[0]).abs().max().item()
            result.append(check)
        return result

    def measure(self, entries):
        measured = []
        for row, enc, before in entries:
            after = self.distribution(enc)
            initial, edited = self.scores(enc, before), self.scores(enc, after)
            kl = (before.exp() * (before - after)).sum(dim=-1).mean().item()
            measured.append({"ref": row["ref"], "predicate": row["predicate"], "group": row.get("group", "target"),
                             "baseline": initial, "edited": edited,
                             "span_logp_drop": initial["span_mean_logp"] - edited["span_mean_logp"],
                             "gold_span_forward_kl": kl})
        return measured

    def run(self, request, layers, relative):
        rows = request["seeds"] + request["probes"] + request["protection"]
        cached = {}
        tests = []

        def key(row):
            return (row["ref"], tuple(row["span"]))

        for row in rows:
            entry = {"ref": row["ref"], "span": row["span"], "group": row.get("group", "target")}
            if "group" not in row:
                entry["recall"] = self.recall(row)
            try:
                enc = self.encode(row["question"], row)
            except AlignmentError as exc:
                tests.append(dict(entry, status="UNALIGNED", reason=str(exc)))
                continue
            dist = self.distribution(enc)
            cached[key(row)] = (row, enc, dist)
            if "worlds" in row:
                entry["world_alignment"] = self.worlds(row, enc, dist)
            tests.append(dict(entry, status="ALIGNED", baseline=self.scores(enc, dist)))

        result = {"author": request["author"], "preflight": tests, "trials": []}
        seeds = request["seeds"]
        matched = {r["predicate"] for r in request["protection"] if r["group"] == "same_relation" and key(r) in cached}
        if any(key(s) not in cached or s["predicate"] not in matched for s in seeds):
            return dict(result, status="BLOCKED_UNALIGNED_SEED_OR_MATCHED_PROTECTION")
        controls = [cached[key(r)] for r in request["probes"] + request["protection"] if key(r) in cached]
        for layer in layers:
            weight = self.layers[layer].mlp.down_proj.weight
            for fit, held in (seeds, seeds[::-1]):
                _, fit_ids, base = cached[key(fit)]
                grad = self.step_gradient(layer, fit_ids)
                with trial_step(weight, grad, relative) as step:
                    measurements = self.measure([cached[key(fit)], cached[key(held)]] + controls) if step["status"] == "MEASURED" else []
                replay = (base - self.distribution(fit_ids)).abs().max().item()
                result["trials"].append({"layer": layer, "fit": fit["ref"], "held_seed": held["ref"], "step": step,
                                         "scores": measurements, "restore_max_abs_logp_delta": replay})
        return dict(result, status="DEVELOPMENT_DIAGNOSTIC_ONLY")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--check-input", action="store_true", help="validate without importing torch or transformers")
    parser.add_argument("--model", type=Path, help="explicit local TOFU full checkpoint (no download)")
    parser.add_argument("--device", help="explicit device, e.g. cpu or cuda:0")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--template", default="llama3-chat", choices=("llama3-chat", "llama2-chat"))
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--relative-step", type=float, help="requested relative Frobenius norm of the trial update")
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="new JSON result path")
    args = parser.parse_args()
    try:
        requests = development_requests(read_json(args.development))
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"R02: {exc}\n")
    if args.check_input:
        print(json.dumps({"status": "DEV_INPUT_OK", "requests": len(requests)}))
        return
    if not args.model or not args.model.is_dir() or not args.device or not args.output:
        parser.error("a run requires an existing --model directory, --device and a new --output")
    if args.output.exists():
        parser.error("--output already exists")
    if args.relative_step is None or not math.isfinite(args.relative_step) or args.relative_step <= 0:
        parser.error("a run requires a positive finite --relative-step")
    if min(args.max_input_tokens, args.max_new_tokens) <= 0:
        parser.error("token limits must be positive")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        parser.exit(2, f"R02 needs torch and transformers in the chosen runtime: {exc}\n")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model_dir = str(args.model.resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        parser.error("the diagnostic requires the fast tokenizer and its character offsets")
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=getattr(torch, args.dtype),
                                                attn_implementation="eager", local_files_only=True,
                                                trust_remote_code=False)
    if model.config.model_type != "llama":
        parser.error("this implementation expects a Llama CausalLM with model.layers[*].mlp.down_proj")
    runner = Runner(model.to(device), tokenizer, device, args.template, args.max_input_tokens, args.max_new_tokens)
    layers = candidate_layers(len(runner.layers), args.layers)
    report = {"status": "DEVELOPMENT_DIAGNOSTIC_ONLY", "model": model_dir,
              "development": str(args.development.resolve()), "device": str(device), "dtype": args.dtype,
              "seed": args.seed, "template": args.template, "layers": layers, "relative_step": args.relative_step,
              "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens,
              "requests": [runner.run(request, layers, args.relative_step) for request in requests]}
    write_new(args.output, report)
    print(json.dumps({"status": report["status"], "requests": len(requests), "output": str(args.output)}))


if __name__ == "__main__":
    main()
