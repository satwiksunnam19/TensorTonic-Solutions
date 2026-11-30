import torch

def full_attention_residual(embedding: torch.Tensor, previous_outputs: torch.Tensor, pseudo_query: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """
    Returns a dictionary containing retrieved representations and depth-attention weights.
    """
    # pass
    if isinstance(previous_outputs,torch.Tensor):
        previous_outputs=list(previous_outputs)
    sources=[embedding]+previous_outputs 
    sources=torch.stack(sources)
    rms = torch.sqrt(sources.pow(2).mean(dim=-1, keepdim=True) + eps)
    keys=sources/rms 
    phi = torch.exp((keys * pseudo_query).sum(dim=-1))
    alpha=phi/phi.sum(dim=0,keepdim=True)
    h_l = (alpha.unsqueeze(-1) * sources).sum(dim=0) 
    return  {"retrieved_representation": h_l, "attention_weights": alpha}
