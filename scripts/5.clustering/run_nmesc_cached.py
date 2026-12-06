"""Experiment F: NeMo NME speaker count + spectral clustering of cached TitaNet embeddings.

Run with the project's .venv-titanet-nmesc Python interpreter. Uses no reference RTTM.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from nemo.collections.asr.parts.utils.offline_clustering import (
    NMESC,
    getAffinityGraphMat,
)


def resolve_device(requested):
    if requested == 'cpu':
        return torch.device('cpu')
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but no CUDA device is available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--output-labels', default='cluster_labels_nmesc.npy')
    parser.add_argument('--max-speakers', type=int, default=12)
    parser.add_argument('--max-rp-threshold', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f'NMESC device: {device} ({device_name}); final sklearn clustering runs on CPU')
    root = args.embedding_dir
    x = np.load(root / 'embeddings.npy')
    if x.ndim != 2 or x.shape[0] < 3 or not np.isfinite(x).all():
        raise ValueError(f'Expected finite (N,D) embeddings with N>=3; got {x.shape}')
    if not (1 <= args.max_speakers < x.shape[0]):
        raise ValueError('--max-speakers must be >= 1 and smaller than number of windows')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError('Zero embedding found')
    x = (x / norm).astype(np.float32)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # NeMo uses a cosine-affinity matrix as the NMESC input.
    z = torch.from_numpy(x).to(device)
    affinity = z @ z.T
    affinity = 0.5 * (affinity + affinity.T)

    nmesc = NMESC(
        mat=affinity,
        max_num_speakers=args.max_speakers,
        max_rp_threshold=args.max_rp_threshold,
        sparse_search=True,
        sparse_search_volume=30,
        nme_mat_size=512,
        use_subsampling_for_nme=True,
        parallelism=False,
        cuda=device.type == 'cuda',
        device=device,
    )
    estimated_k, p_hat = nmesc.forward()
    k = int(torch.as_tensor(estimated_k).item())
    p = int(torch.as_tensor(p_hat).item())
    if not (1 <= k <= args.max_speakers):
        raise RuntimeError(f'Unexpected estimated speaker count {k}; script supports K>=1 and K<=max_speakers={args.max_speakers}')
    graph = getAffinityGraphMat(affinity, p)
    graph_np = torch.as_tensor(graph).cpu().numpy().astype(np.float64)
    graph_np = np.maximum(0.0, 0.5 * (graph_np + graph_np.T))
    np.fill_diagonal(graph_np, 1.0)

    # Final labels use sklearn's spectral clustering (precomputed NeMo k-NN graph).
    # This is NOT the exact complete NeMo speaker-clustering implementation.
    model = SpectralClustering(
        n_clusters=k,
        affinity='precomputed',
        assign_labels='kmeans',
        random_state=args.seed,
        n_init=20,
    )
    labels = model.fit_predict(graph_np).astype(np.int64)
    output = root / args.output_labels
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, labels)
    counts = {str(int(label)): int(count) for label, count in zip(*np.unique(labels, return_counts=True))}
    summary = {'method': 'NeMo NMESC count and graph + sklearn spectral clustering',
               'embedding_file': str(root / 'embeddings.npy'),
               'number_of_windows': int(len(labels)), 'estimated_k': k,
               'graph_neighbors_p': p, 'cluster_sizes': counts, 'seed': args.seed,
               'max_num_speakers': args.max_speakers, 'max_rp_threshold': args.max_rp_threshold,
               'labels': str(output)}
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
