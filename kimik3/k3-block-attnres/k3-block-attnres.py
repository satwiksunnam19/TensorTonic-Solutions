import torch

def _read_depth_sources(sources, pseudo_query, eps):
    normalized = sources / torch.sqrt(sources.square().mean(dim=-1, keepdim=True) + eps)
    logits = (normalized * pseudo_query).sum(dim=-1)
    weights = torch.softmax(logits, dim=0)
    retrieved = (weights.unsqueeze(-1) * sources).sum(dim=0)
    return retrieved, weights

def block_attention_residual(embedding: torch.Tensor, previous_outputs: torch.Tensor, pseudo_query: torch.Tensor, block_size: int, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """
    Returns a dictionary containing the retrieved values, depth weights, and block sources.
    """
    # pass
    if isinstance(previous_outputs,torch.Tensor):
        L=previous_outputs.shape[0] 
        previous_outputs=list(previous_outputs)
    else: 
        L= len(previous_outputs)
    full_blocks=L//block_size
    partial_blocks= L % block_size
    # sources=[embedding]+previous_outputs 
    block_sources=[embedding]
    for j in range(full_blocks):
        block=previous_outputs[j*block_size:(j+1)*block_size]
        block_sources.append(sum(block))
    if partial_blocks > 0 :
        partial = previous_outputs[full_blocks*block_size:]
        block_sources.append(sum(partial))

    retrieved, weights =_read_depth_sources(torch.stack(block_sources),pseudo_query,eps)

    return {"retrieved_representation": retrieved, "attention_weights": weights, "block_sources": torch.stack(block_sources)}

    