"""Fixed-SID Transformer, full-vocabulary training and constrained decoding."""
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS = 0, 1, 2
# Kept for existing upstream SID preparation scripts.
METHODS = {"A": ("residual_kmeans", "outputs/tencentgr_sid_5000.json")}


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def log(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
    print(json.dumps(value, allow_nan=False), flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PrefixTree:
    """Levelwise prefix transitions; final states map back to candidate RIDs."""

    def __init__(self, transitions, tokens, leaf_rids):
        self.transitions = transitions
        self.tokens = tokens
        self.leaf_rids = leaf_rids
        self.length = len(tokens)

    @classmethod
    def build(cls, paths, rids):
        assert len(np.unique(paths, axis=0)) == len(rids)
        states = np.zeros(len(paths), dtype=np.int64)
        state_count = 1
        transitions, tokens = [], []
        for depth in range(paths.shape[1]):
            choices = np.unique(paths[:, depth])
            prefixes, next_states = np.unique(paths[:, :depth + 1], axis=0, return_inverse=True)
            table = np.full((state_count, len(choices)), -1, dtype=np.int32)
            table[states, np.searchsorted(choices, paths[:, depth])] = next_states
            transitions.append(torch.from_numpy(table))
            tokens.append(torch.from_numpy(choices))
            states, state_count = next_states, len(prefixes)
        leaves = np.empty(state_count, dtype=np.int64)
        leaves[states] = rids
        result = cls(transitions, tokens, torch.from_numpy(leaves))
        assert np.array_equal(result.walk(torch.from_numpy(paths)).numpy(), rids)
        return result

    def walk(self, paths):
        states = torch.zeros(len(paths), dtype=torch.long, device=paths.device)
        for depth in range(paths.shape[1]):
            columns = torch.searchsorted(self.tokens[depth], paths[:, depth].contiguous())
            if (columns >= len(self.tokens[depth])).any():
                raise ValueError("Token is outside the SID position vocabulary")
            if not torch.equal(self.tokens[depth][columns], paths[:, depth]):
                raise ValueError("Invalid SID token")
            states = self.transitions[depth][states, columns].long()
            if (states < 0).any():
                raise ValueError("SID is absent from the candidate tree")
        if paths.shape[1] != self.length:
            raise ValueError("Incomplete SID")
        return self.leaf_rids[states]

    def legal_next(self, prefix):
        state = 0
        for depth, token in enumerate(prefix):
            positions = (self.tokens[depth] == token).nonzero().flatten()
            if len(positions) != 1:
                return []
            state = int(self.transitions[depth][state, positions[0]])
            if state < 0:
                return []
        if len(prefix) == self.length:
            return [EOS]
        return self.tokens[len(prefix)][self.transitions[len(prefix)][state] >= 0].tolist()

    def to(self, device):
        return PrefixTree([t.to(device) for t in self.transitions],
                          [t.to(device) for t in self.tokens], self.leaf_rids.to(device))

    def save(self, path):
        arrays = {f"transition_{i}": value.cpu().numpy() for i, value in enumerate(self.transitions)}
        arrays.update({f"tokens_{i}": value.cpu().numpy() for i, value in enumerate(self.tokens)})
        np.savez_compressed(path, **arrays, leaf_rids=self.leaf_rids.cpu().numpy(), length=self.length)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            length = int(data["length"])
            return cls([torch.from_numpy(data[f"transition_{i}"].copy()) for i in range(length)],
                       [torch.from_numpy(data[f"tokens_{i}"].copy()) for i in range(length)],
                       torch.from_numpy(data["leaf_rids"].copy()))


class SIDTransformer(nn.Module):
    def __init__(self, vocab_size, config, dropout=None):
        super().__init__()
        dim = config["d_model"]
        self.scale = math.sqrt(dim)
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.position = nn.Embedding(config["max_history"] * 4 + 2, dim)
        self.transformer = nn.Transformer(
            d_model=dim, nhead=config["nhead"], num_encoder_layers=config["encoder_layers"],
            num_decoder_layers=config["decoder_layers"], dim_feedforward=config["ffn_dim"],
            dropout=config["dropout"] if dropout is None else dropout, batch_first=True)
        self.transformer.encoder.enable_nested_tensor = False
        self.transformer.encoder.use_nested_tensor = False

    def embed(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        return self.embedding(tokens) * self.scale + self.position(positions)[None, :, :]

    def encode(self, source):
        mask = source.eq(PAD)
        memory = self.transformer.encoder(self.embed(source), src_key_padding_mask=mask)
        return memory, mask

    def decode(self, target, memory, memory_mask):
        causal = torch.ones(target.shape[1], target.shape[1], dtype=torch.bool, device=target.device).triu(1)
        hidden = self.transformer.decoder(self.embed(target), memory, tgt_mask=causal,
                                          tgt_key_padding_mask=target.eq(PAD), memory_key_padding_mask=memory_mask)
        return F.linear(hidden, self.embedding.weight)

    def forward(self, source, decoder_input):
        return self.decode(decoder_input, *self.encode(source))


def load_data(root, method):
    config = read_json(root / "config.json")
    manifest = read_json(root / method / "manifest.json")
    folder = root / method
    assert file_hash(folder / "fixed_sid_map.json") == manifest["sid_source_sha256"]
    assert file_hash(folder / "vocab.json") == manifest["vocab_sha256"]
    assert file_hash(folder / "trie.npz") == manifest["trie_sha256"]
    mapping = read_json(folder / "fixed_sid_map.json")["id_to_sid"]
    vocab = read_json(folder / "vocab.json")
    tokens = {int(rid): [vocab["position_lookup"][d][str(value)] for d, value in enumerate(sid)]
              for rid, sid in mapping.items()}
    rows = torch.load(root / "samples.pt", map_location="cpu", weights_only=False)
    encoded = {}
    for split, samples in rows.items():
        encoded[split] = []
        for row in samples:
            source = list(itertools.chain.from_iterable(tokens.get(rid, [3, 4, 5, 6]) for rid in row["history"]))
            encoded[split].append((source or [BOS], tokens.get(row["target"])))
    return config, manifest, vocab, rows, encoded, read_json(root / "sample_indices.json")


def collate(encoded, indices, device):
    inputs = [torch.tensor(encoded[i][0], dtype=torch.long) for i in indices]
    source = nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=PAD).to(device)
    labels = torch.tensor([encoded[i][1] + [EOS] for i in indices], dtype=torch.long, device=device)
    decoder = torch.cat([torch.full((len(indices), 1), BOS, device=device), labels[:, :-1]], dim=1)
    assert torch.equal(decoder[:, 1:], labels[:, :-1])
    return source, decoder, labels


def source_batch(encoded, indices, device):
    return nn.utils.rnn.pad_sequence([torch.tensor(encoded[i][0]) for i in indices],
                                    batch_first=True, padding_value=PAD).to(device)


def beam_search(next_logits, trie, batch_size, beam_size, device, trace=False):
    paths = torch.empty(batch_size, 1, 0, dtype=torch.long, device=device)
    states = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
    scores = torch.zeros(batch_size, 1, device=device)
    traces = []
    for depth in range(trie.length):
        # The normalizer includes the complete model vocabulary before any constraints.
        log_probability = F.log_softmax(next_logits(paths).float(), dim=-1)
        children = trie.transitions[depth][states.clamp_min(0)]
        local_scores = log_probability.index_select(-1, trie.tokens[depth])
        candidate_scores = (scores[:, :, None] + local_scores).masked_fill(children < 0, -torch.inf)
        flattened = candidate_scores.flatten(1)
        width = min(beam_size, flattened.shape[1])
        # Stable sorting gives lower parent index, then lower token ID priority on ties.
        choices = torch.argsort(flattened, dim=1, descending=True, stable=True)[:, :width]
        scores = flattened.gather(1, choices)
        parents = choices // len(trie.tokens[depth])
        columns = choices % len(trie.tokens[depth])
        paths = torch.cat([paths.gather(1, parents[:, :, None].expand(-1, -1, depth)),
                           trie.tokens[depth][columns][:, :, None]], dim=-1)
        states = children.flatten(1).gather(1, choices).long()
        if trace:
            traces.append({"depth": depth + 1, "prefixes": paths[0, :5].tolist(),
                           "cumulative_scores": scores[0, :5].tolist()})
    eos_log_probability = F.log_softmax(next_logits(paths).float(), dim=-1)[:, :, EOS]
    scores = scores + eos_log_probability
    order = torch.argsort(scores, descending=True, dim=1, stable=True)
    paths = paths.gather(1, order[:, :, None].expand(-1, -1, trie.length))
    states = states.gather(1, order)
    scores = scores.gather(1, order)
    rids = trie.leaf_rids[states.clamp_min(0)]
    rids = rids.masked_fill(~scores.isfinite(), -1)
    if trace:
        traces.append({"depth": "EOS", "prefixes": paths[0, :5].tolist(),
                       "cumulative_scores": scores[0, :5].tolist(), "rids": rids[0, :5].tolist()})
    return paths, rids, scores, traces


def model_search(model, source, trie, beam_size, trace=False):
    memory, mask = model.encode(source)

    def next_logits(paths):
        batch, width, depth = paths.shape
        target = torch.cat([torch.full((batch, width, 1), BOS, device=source.device), paths], dim=-1)
        output = model.decode(target.reshape(batch * width, depth + 1),
                              memory.repeat_interleave(width, dim=0), mask.repeat_interleave(width, dim=0))
        return output[:, -1].reshape(batch, width, -1)

    return beam_search(next_logits, trie, len(source), beam_size, source.device, trace)


@torch.inference_mode()
def evaluate(model, trie, encoded, rows, indices, config, output=None, beam_size=None):
    model.eval()
    device = next(model.parameters()).device
    beam = config["beam_size"] if beam_size is None else beam_size
    counts = Counter()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    stream = Path(output).open("w", encoding="utf-8") if output else None
    try:
        for start in range(0, len(indices), config["eval_batch_size"]):
            chosen = indices[start:start + config["eval_batch_size"]]
            source = source_batch(encoded, chosen, device)
            paths, predictions, scores, _ = model_search(model, source, trie, beam)
            pred_cpu = predictions.cpu().tolist()
            score_cpu = scores.cpu().tolist()
            for index, predicted, score in zip(chosen, pred_cpu, score_cpu):
                valid = [rid for rid in predicted if rid >= 0]
                assert len(valid) == len(set(valid))
                target = rows[index]["target"]
                counts["samples"] += 1
                counts["valid_sequences"] += len(valid)
                counts["emitted_sequences"] += len(valid)
                counts["short_return_count"] += len(valid) < min(20, beam)
                for k in (5, 10, 20):
                    counts[f"returned_{k}"] += len(valid) >= k
                    if target in valid[:k]:
                        rank = valid.index(target) + 1
                        counts[f"hit_{k}"] += 1
                        counts[f"ndcg_{k}"] += 1 / math.log2(rank + 1)
                if stream:
                    stream.write(json.dumps({"source_index": index, "user_id": rows[index]["user_id"],
                                 "cutoff": rows[index]["cutoff"], "target_rid": target,
                                 "predicted_rids": valid[:20], "scores_including_eos": score[:min(20, len(valid))]}) + "\n")
            # All finite complete paths must map back through the same candidate tree.
            finite = scores.isfinite()
            assert torch.equal(trie.walk(paths[finite]), predictions[finite])
    finally:
        if stream:
            stream.close()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    n = counts["samples"]
    result = {"samples": n, "beam_size": beam, "seconds": seconds, "ms_per_sample": seconds * 1000 / n,
              "sid_valid_rate": counts["valid_sequences"] / max(1, counts["emitted_sequences"]),
              "short_return_count": counts["short_return_count"]}
    for k in (5, 10, 20):
        result[f"Recall@{k}"] = counts[f"hit_{k}"] / n
        result[f"NDCG@{k}"] = counts[f"ndcg_{k}"] / n
        result[f"return_{k}_distinct_rate"] = counts[f"returned_{k}"] / n
    return result


def model_checks(model, encoded, indices, device):
    model.eval()
    with torch.no_grad():
        source, decoder, labels = collate(encoded, indices[:2], device)
        original = model(source, decoder)
        changed = decoder.clone()
        changed[:, -1] = (changed[:, -1] + 1) % model.embedding.num_embeddings
        assert torch.allclose(original[:, :-1], model(source, changed)[:, :-1], atol=2e-5, rtol=1e-4)
        padded = F.pad(source, (0, 1), value=PAD)
        assert torch.allclose(original, model(padded, decoder), atol=2e-5, rtol=1e-4)
        assert (labels[:, -1] == EOS).all()


def overfit(root, method, strict=False, diagnostic_lr=None, initialize_from=None):
    config, manifest, vocab, rows, encoded, indices = load_data(root, method)
    stage = "overfit_strict" if strict else "overfit"
    if diagnostic_lr is not None:
        stage += f"_lr{diagnostic_lr:g}"
    folder = root / method / stage
    folder.mkdir()
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SIDTransformer(len(vocab["id_to_token"]), config, dropout=0.0).to(device)
    if initialize_from is not None:
        initialization = torch.load(initialize_from, map_location=device, weights_only=False)
        assert initialization["diagnostic_config"]["sample_indices"] == indices["overfit"]
        model.load_state_dict(initialization["model"])
    chosen = indices["overfit"]
    source, decoder, labels = collate(encoded["train"], chosen, device)
    model_checks(model, encoded["train"], chosen, device)
    learning_rate = 0.003 if diagnostic_lr is None else diagnostic_lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0)
    trie = PrefixTree.load(root / method / "trie.npz").to(device)
    passed = False
    for step in range(1, 1201):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(source, decoder)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                token_accuracy = (model(source, decoder).argmax(-1) == labels).float().mean().item()
                _, predictions, _, _ = model_search(model, source, trie, 1)
                exact = (predictions[:, 0] == torch.tensor([rows["train"][i]["target"] for i in chosen], device=device)).float().mean().item()
            log(folder / "training.jsonl", {"step": step, "loss": loss.item(),
                                            "teacher_forced_token_accuracy": token_accuracy,
                                            "free_greedy_sid_exact_match": exact})
            threshold = 1.0 if strict else 0.98
            if token_accuracy >= threshold and exact >= threshold:
                passed = True
                break
    result = {"passed": passed, "steps": step, "sample_indices": chosen, "dropout": 0.0,
              "pass_threshold": 1.0 if strict else 0.98,
              "learning_rate": learning_rate, "initialization_checkpoint": str(initialize_from) if initialize_from else None,
              "teacher_forced_token_accuracy": token_accuracy,
              "free_greedy_sid_exact_match": exact}
    result["constrained_beam"] = evaluate(model, trie, encoded["train"], rows["train"], chosen, config,
                                          folder / "predictions.jsonl")
    save_json(folder / "result.json", result)
    torch.save({"model": model.state_dict(), "diagnostic_config": result}, folder / "diagnostic.pt")
    if not passed:
        raise RuntimeError(f"{method}: overfit failed; inspect {folder}")
    print("OVERFIT PASSED", method, json.dumps(result), flush=True)


def save_checkpoint(path, model, optimizer, epoch, best, config, manifest):
    temporary = path.with_suffix(".saving")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "best_metric": best, "config": config, "manifest": manifest,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, temporary)
    temporary.replace(path)


def train(root, method, resume=False, smoke=False, patience=None):
    if patience is not None and patience < 1:
        raise ValueError('Early-stopping patience must be positive')
    if smoke:
        patience = None
    config, manifest, vocab, rows, encoded, indices = load_data(root, method)
    stage = "smoke" if smoke else "formal"
    folder = root / method / stage
    if folder.exists() and not resume:
        raise FileExistsError(folder)
    folder.mkdir(exist_ok=resume)
    if not smoke:
        assert read_json(root / method / "overfit/result.json")["passed"]
        assert (root / method / "smoke/result.json").exists()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config["seed"])
    model = SIDTransformer(len(vocab["id_to_token"]), config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    trie = PrefixTree.load(root / method / "trie.npz").to(device)
    first_epoch, best = 1, -1.0
    train_indices = indices["smoke_train"] if smoke else indices["train"]
    validation_indices = indices["smoke_validation"] if smoke else indices["validation"]
    if resume:
        resume_path = folder / "last.pt"
        if not resume_path.exists():
            resume_path = folder / "in_progress.pt"
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        assert checkpoint["config"] == config and checkpoint["manifest"] == manifest
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_epoch, best = checkpoint["epoch"] + 1, checkpoint["best_metric"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint["cuda_rng"]])
        if resume_path.name == "in_progress.pt":
            recovered_metrics = evaluate(model, trie, encoded["validation"], rows["validation"],
                                         validation_indices, config,
                                         folder / f"validation_epoch_{checkpoint['epoch']}.jsonl")
            recovered_score = recovered_metrics[config["checkpoint_metric"]]
            if recovered_score > best:
                best = recovered_score
                save_checkpoint(folder / "best.pt", model, optimizer, checkpoint["epoch"], best, config, manifest)
            save_checkpoint(folder / "last.pt", model, optimizer, checkpoint["epoch"], best, config, manifest)
            log(folder / "training.jsonl", {"epoch": checkpoint["epoch"], "recovered_validation": recovered_metrics})
    epochs = 1 if smoke else config["epochs"]
    completed_epoch = first_epoch - 1
    best_epoch = (torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)['epoch']
                  if (folder / 'best.pt').exists() else 0)
    save_json(folder / "config.json", {**config, "method": manifest["method"], "stage": stage,
              "parameter_count": sum(p.numel() for p in model.parameters()), "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch_version": torch.__version__})
    for epoch in range(first_epoch, epochs + 1):
        if patience is not None and completed_epoch - best_epoch >= patience:
            break
        model.train()
        order = train_indices.copy()
        random.Random(config["seed"] + epoch).shuffle(order)
        total_loss, steps = 0.0, 0
        started = time.perf_counter()
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            source, decoder, labels = collate(encoded["train"], batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(source, decoder)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch)
            steps += 1
        training_seconds = time.perf_counter() - started
        # Save a resumable checkpoint before expensive validation too.
        save_checkpoint(folder / "in_progress.pt", model, optimizer, epoch, best, config, manifest)
        metrics = evaluate(model, trie, encoded["validation"], rows["validation"], validation_indices, config,
                           folder / f"validation_epoch_{epoch}.jsonl")
        metric = metrics[config["checkpoint_metric"]]
        if metric > best:
            best = metric
            best_epoch = epoch
            save_checkpoint(folder / "best.pt", model, optimizer, epoch, best, config, manifest)
        save_checkpoint(folder / "last.pt", model, optimizer, epoch, best, config, manifest)
        log(folder / "training.jsonl", {"method": method, "epoch": epoch, "steps": steps,
                                        "train_loss": total_loss / len(order), "training_seconds": training_seconds,
                                        "validation": metrics, "best_selection_metric": best})
        completed_epoch = epoch
    save_json(folder / "result.json", {"stage": stage, "completed_epochs": completed_epoch,
              "max_epochs": epochs, "best_epoch": best_epoch, "patience": patience,
              "stopped_early": completed_epoch < epochs,
              "best_selection_metric": best, "selection_metric": config["checkpoint_metric"]})


def load_model(root, method, checkpoint_name="best.pt"):
    config, manifest, vocab, rows, encoded, indices = load_data(root, method)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(root / method / "formal" / checkpoint_name, map_location=device, weights_only=False)
    assert checkpoint["manifest"] == manifest and checkpoint["config"] == config
    model = SIDTransformer(len(vocab["id_to_token"]), config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    trie = PrefixTree.load(root / method / "trie.npz").to(device)
    return config, vocab, rows, encoded, indices, checkpoint, model, trie


@torch.inference_mode()
def final_evaluation(root, method, output_dir=None):
    config, vocab, rows, encoded, indices, checkpoint, model, trie = load_model(root, method)
    folder = root / method / "formal" if output_dir is None else output_dir
    if output_dir is not None:
        folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for split in ("validation", "test"):
        results[split] = evaluate(model, trie, encoded[split], rows[split], indices[split], config,
                                  folder / f"{split}_predictions.jsonl")
    results["test_all_original_samples_including_unencodable"] = {
        f"Recall@{k}": results["test"][f"Recall@{k}"] * len(indices["test"]) / len(rows["test"])
        for k in (5, 10, 20)}
    results["checkpoint_epoch"] = checkpoint["epoch"]
    results["parameters"] = sum(p.numel() for p in model.parameters())
    results["single_target_recall_equals_hit"] = True
    save_json(folder / "metrics.json", results)
    print("FINAL", method, json.dumps(results), "saved", folder.resolve(), flush=True)
    return results
