"""Encode text vectors with three frozen residual codebooks."""
import numpy as np
import torch


@torch.no_grad()
def encode_vectors(vectors, centers, batch_size=4096):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    books = torch.as_tensor(centers, dtype=torch.float32, device=device)
    result = []
    for start in range(0, len(vectors), batch_size):
        residual = torch.as_tensor(vectors[start:start+batch_size], dtype=torch.float32, device=device)
        codes = []
        for book in books:
            distances = (residual.square().sum(1, keepdim=True)
                         + book.square().sum(1)[None, :] - 2 * residual @ book.T)
            indices = distances.argmin(1)
            residual = residual - book[indices]
            codes.append(indices)
        result.append(torch.stack(codes, dim=1).cpu().numpy())
    return np.concatenate(result)
