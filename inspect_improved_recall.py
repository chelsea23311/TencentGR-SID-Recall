"""Generate candidate ads for one user with prefix scores."""
import argparse
import math
from pathlib import Path
import time
import torch
from torch.nn import functional as F
import calibrate_sid_prior as c
import improve_generative_recall as h
import local_sid_recall as e


def initialize():
    torch.set_num_threads(4)
    h.install()


@torch.inference_mode()
def infer(root, user_id=None):
    frozen = e.read_json(root / 'frozen_selection_before_test.json')
    folder, data, prior = c.load_selected(root)
    config, vocab, rows, encoded, indices, checkpoint, model, trie = data
    assert str(folder) == frozen['source_folder']
    matches = [i for i in indices['test']
               if user_id is None or rows['test'][i]['user_id'] == user_id]
    if not matches:
        raise ValueError(f'No retained test sample for user {user_id}')
    i = matches[0]  # First sample, never chosen based on whether prediction hits.
    source = e.source_batch(encoded['test'], [i], next(model.parameters()).device)
    setting = frozen['setting']
    search = c.CalibratedSearch(prior, setting)
    paths, rids, scores, trace = search(model, source, trie, config['beam_size'], trace=True)
    for stage in trace:
        stage['prefix_tokens'] = [[vocab['id_to_token'][t] for t in prefix]
                                  for prefix in stage['prefixes']]
    memory, memory_mask = model.encode(source)
    context = prior.context(source)
    selected = paths[0, 0].tolist()
    cumulative, selected_trace = 0.0, []
    for depth, token in enumerate(selected + [e.EOS]):
        prefix = torch.tensor(selected[:depth], device=source.device).long().reshape(1, 1, depth)
        decoder = torch.tensor([[e.BOS] + selected[:depth]], device=source.device)
        neural = F.log_softmax(model.decode(decoder, memory, memory_mask)[0, -1].float()
                               / setting['temperature'], dim=-1)
        previous = prior.log_prob(prefix, context, setting['prior'])[0, 0]
        weight = setting['model_weight']
        if weight == 1:
            mixed = neural
        elif weight == 0:
            mixed = previous
        else:
            mixed = torch.logaddexp(neural + math.log(weight), previous + math.log1p(-weight))
        assert abs(float(mixed.logsumexp(-1))) < 3e-6, 'Mixture must normalize before trie masking'
        logp = F.log_softmax(mixed, dim=-1)
        cumulative += float(logp[token])
        selected_trace.append({'token': vocab['id_to_token'][token],
                               'neural_log_probability': float(neural[token]),
                               'mixture_log_probability': float(logp[token]),
                               'cumulative_score': cumulative})
    assert abs(cumulative - float(scores[0, 0])) < 5e-5
    mapping = e.read_json(folder / 'A/fixed_sid_map.json')['id_to_sid']
    top = []
    for path, rid, score in zip(paths[0, :20].tolist(), rids[0, :20].tolist(), scores[0, :20].tolist()):
        sid = mapping[str(rid)]
        expected = [vocab['position_lookup'][d][str(v)] for d, v in enumerate(sid)]
        assert path == expected
        top.append({'rid': rid, 'sid': sid, 'score_including_eos': score})
    output = root / 'final_evaluation' / f"example_{rows['test'][i]['user_id']}_{time.time_ns()}.json"
    e.save_json(output, {'source_index': i, 'selection': setting,
        'sample': rows['test'][i], 'beam_trace': trace,
        'token_scores': selected_trace, 'top20': top})
    print('EXAMPLE', output, 'top1', top[0], flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['infer'])
    parser.add_argument('--root', type=Path, default=h.DEFAULT_ROOT)
    parser.add_argument('--user-id', type=int)
    args = parser.parse_args()
    initialize()
    infer(args.root, args.user_id)
