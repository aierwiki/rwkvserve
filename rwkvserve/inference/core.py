"""
RWKV Inference Core - Unified Sampling and State Management

This module provides core inference functionality shared by InferencePipeline and BatchGenerator.

Components:
1. TokenSampler - Unified token sampler (supports top-k, top-p, temperature)
"""

import torch
import torch.nn.functional as F
from typing import Any, Callable, List, Tuple, Optional


class TokenSampler:
    """
    Unified token sampler.
    
    Supports multiple sampling strategies:
    - greedy (argmax)
    - temperature sampling
    - top-k sampling
    - top-p (nucleus) sampling
    - combined strategies
    
    Features:
    - Numerically stable (uses log_softmax or max subtraction)
    - Supports CPU/GPU
    - Supports single and batch sampling
    - Handles NaN/Inf cases
    
    Config:
    - _max_valid_token_id: Maximum valid token ID (out-of-range tokens are banned)
    
    Note: token_id=0 is not banned as it may be a valid EOS token (e.g. <|im_end|>)
    """
    
    @staticmethod
    def sample(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        logit_bias: Optional[dict] = None,
        logits_processor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[int, float]:
        """
        Single-token sampling from logits.
        
        Args:
            logits: [vocab_size] - unnormalized logits (should be fp32)
            temperature: Temperature parameter (higher = more random)
            top_p: Nucleus sampling parameter (keep tokens with cumulative prob <= top_p)
            top_k: Top-k sampling parameter (only consider top k tokens, 0 = disabled)
            logit_bias: Mapping of token ID to bias value (adjusts token probability)
            logits_processor: Optional logits processing function (e.g. for JSON Schema constraints)
        
        Returns:
            token_id: Sampled token ID
            log_prob: Corresponding log probability
        """
        if logits.dim() != 1:
            raise ValueError(f"Single sampling requires 1D logits, got shape {logits.shape}")
        
        # Ban out-of-vocabulary tokens. Work on a private copy so the caller's
        # tensor (possibly a view into a larger batch buffer) is never mutated.
        max_valid_token_id = getattr(TokenSampler, '_max_valid_token_id', None)
        if max_valid_token_id is not None and max_valid_token_id + 1 < len(logits):
            logits = logits.clone()
            logits[max_valid_token_id + 1:] = float('-inf')
        
        # Apply logit_bias (OpenAI compatible; before greedy, which must honor it too).
        # logits may still be the caller's tensor when no vocab ban cloned it — clone
        # defensively before mutating.
        if logit_bias is not None and len(logit_bias) > 0:
            logits = logits.clone()
            for token_id_str, bias in logit_bias.items():
                token_id = int(token_id_str)
                if 0 <= token_id < len(logits):
                    # Clamp bias between -100 and 100 per OpenAI API spec
                    clamped_bias = min(100.0, max(-100.0, bias))
                    logits[token_id] += clamped_bias

        # Greedy sampling: return argmax when temperature=0
        if temperature == 0 or temperature < 1e-6:
            token = logits.argmax().item()
            log_prob = F.log_softmax(logits, dim=-1)[token].item()
            return token, log_prob
        
        # Apply temperature (bias is added to the raw logits, as with OpenAI)
        if temperature != 1.0:
            logits = logits / temperature
        
        # Apply logits_processor (e.g. JSON Schema constraints)
        if logits_processor is not None:
            logits = logits_processor(logits)
        
        # Numerically stable softmax (subtract max)
        logits_max = torch.max(logits)
        exp_logits = torch.exp(logits - logits_max)
        probs = exp_logits / torch.sum(exp_logits)
        
        # Fallback to uniform distribution on NaN/Inf
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            probs = torch.ones_like(logits) / len(logits)
        
        # Top-k sampling
        if top_k > 0:
            top_k_probs, top_k_indices = torch.topk(probs, min(top_k, len(probs)))
            top_k_probs = top_k_probs / top_k_probs.sum()
            sampled_idx = torch.multinomial(top_k_probs, 1)
            token = top_k_indices[sampled_idx].item()
            logp = torch.log(top_k_probs[sampled_idx] + 1e-10).item()
        
        # Top-p (nucleus) sampling
        elif top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=0)
            cutoff = (cumsum <= top_p).sum().item() + 1
            cutoff = max(1, cutoff)
            
            nucleus_probs = sorted_probs[:cutoff]
            nucleus_indices = sorted_indices[:cutoff]
            nucleus_probs = nucleus_probs / nucleus_probs.sum()
            
            sampled_idx = torch.multinomial(nucleus_probs, 1)
            token = nucleus_indices[sampled_idx].item()
            logp = torch.log(nucleus_probs[sampled_idx] + 1e-10).item()
        
        # Standard sampling (no filtering)
        else:
            sampled_idx = torch.multinomial(probs, 1)
            token = sampled_idx.item()
            logp = torch.log(probs[token] + 1e-10).item()
        
        return token, logp
    
    @staticmethod
    def sample_rows(
        logits: torch.Tensor,
        temperatures: List[float],
        top_ps: List[float],
        top_ks: List[int],
        logit_biases: Optional[List[Optional[dict]]] = None,
    ) -> torch.Tensor:
        """
        Sample one token per row, each row with its own parameters, in a few batched ops.

        Row i is drawn from the same distribution as ``sample(logits[i], temperatures[i],
        top_ps[i], top_k=top_ks[i], logit_bias=logit_biases[i])`` (greedy rows give the same
        argmax): out-of-vocabulary ban, clamped logit_bias, greedy below temperature 1e-6, else
        softmax(logits / temperature) with the uniform fallback for NaN/Inf rows, then top-k
        (which takes precedence) or top-p (the smallest prefix of the sorted probabilities whose
        cumulative sum exceeds top_p).

        Args:
            logits: [B, vocab_size] fp32 (not modified)

        Returns:
            tokens: [B] long tensor on the logits' device (fetch all at once with ``.tolist()``)
        """
        if logits.dim() != 2:
            raise ValueError(f"Row sampling requires 2D logits, got shape {logits.shape}")
        B, V = logits.shape
        device = logits.device

        max_valid_token_id = getattr(TokenSampler, '_max_valid_token_id', None)
        if not any(logit_biases or ()) and all(t == 0 or t < 1e-6 for t in temperatures):
            # All greedy, no bias (the common serving case): argmax over the allowed ids, no [B, V] copy.
            # Same result as banning the rest with -inf (they come last; ties go to the first index).
            if max_valid_token_id is not None and max_valid_token_id + 1 < V:
                return logits[:, :max_valid_token_id + 1].argmax(dim=-1)
            return logits.argmax(dim=-1)

        work = logits
        if max_valid_token_id is not None and max_valid_token_id + 1 < V:
            work = work.clone()
            work[:, max_valid_token_id + 1:] = float('-inf')

        if logit_biases is not None and any(logit_biases):
            rows, cols, vals = [], [], []
            for i, bias in enumerate(logit_biases):
                for token_id_str, value in (bias or {}).items():
                    token_id = int(token_id_str)
                    if 0 <= token_id < V:
                        rows.append(i)
                        cols.append(token_id)
                        vals.append(min(100.0, max(-100.0, value)))   # OpenAI clamp
            if rows:
                if work is logits:
                    work = work.clone()
                work.index_put_((torch.tensor(rows, device=device), torch.tensor(cols, device=device)),
                                torch.tensor(vals, dtype=work.dtype, device=device), accumulate=True)

        greedy = [t == 0 or t < 1e-6 for t in temperatures]
        if all(greedy):
            return work.argmax(dim=-1)
        rand = [i for i in range(B) if not greedy[i]]
        x = work if len(rand) == B else work[torch.tensor(rand, device=device)]

        temps = [float(temperatures[i]) for i in rand]
        if any(t != 1.0 for t in temps):
            x = x / torch.tensor(temps, dtype=x.dtype, device=device).unsqueeze(1)

        # Numerically stable softmax (subtract max), as in sample()
        exp_x = torch.exp(x - x.max(dim=-1, keepdim=True).values)
        probs = exp_x / exp_x.sum(dim=-1, keepdim=True)
        bad = ~torch.isfinite(probs).all(dim=-1, keepdim=True)
        probs = torch.where(bad, torch.full_like(probs, 1.0 / V), probs)

        ks = [int(top_ks[i]) for i in rand]
        ps = [float(top_ps[i]) for i in rand]
        use_k = [k > 0 for k in ks]
        use_p = [k <= 0 and p < 1.0 for k, p in zip(ks, ps)]
        if any(use_k) or any(use_p):
            sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            keep = [min(k, V) if k > 0 else V for k in ks]
            keep_n = torch.tensor(keep, device=device)
            if any(use_p):
                top_p = torch.tensor(ps, dtype=probs.dtype, device=device).unsqueeze(1)
                cutoff = ((sorted_probs.cumsum(dim=-1) <= top_p).sum(dim=-1) + 1).clamp(min=1)
                keep_n = torch.where(torch.tensor(use_p, device=device), cutoff, keep_n)
            kept = torch.arange(V, device=device).unsqueeze(0) < keep_n.unsqueeze(1)
            picked = torch.multinomial(sorted_probs.masked_fill(~kept, 0.0), 1)
            tokens = sorted_idx.gather(1, picked).squeeze(1)
        else:
            tokens = torch.multinomial(probs, 1).squeeze(1)

        if len(rand) == B:
            return tokens
        out = work.argmax(dim=-1)   # greedy rows
        out[torch.tensor(rand, device=device)] = tokens
        return out

    @staticmethod
    def sample_batch(
        logits_batch: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        logit_bias: Optional[dict] = None,
        logits_processor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Batch sampling (GPU-optimized).
        
        Args:
            logits_batch: [B, vocab_size] - batch logits
            temperature: Temperature parameter
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            logit_bias: Mapping of token ID to bias value
            logits_processor: Optional logits processing function
        
        Returns:
            tokens: [B] - sampled token IDs
            logps: [B] - corresponding log probabilities
        """
        if logits_batch.dim() != 2:
            raise ValueError(f"Batch sampling requires 2D logits, got shape {logits_batch.shape}")
        
        B, embedding_size = logits_batch.shape
        
        # Ban out-of-vocabulary tokens (on a private copy, as in sample(): the caller's
        # logits may be a view into a larger buffer)
        max_valid_token_id = getattr(TokenSampler, '_max_valid_token_id', None)
        if max_valid_token_id is not None and max_valid_token_id + 1 < embedding_size:
            logits_batch = logits_batch.clone()
            logits_batch[:, max_valid_token_id + 1:] = float('-inf')
        
        # Apply logit_bias (OpenAI compatible; before greedy, which must honor it too).
        # logits_batch may still be the caller's tensor when no vocab ban cloned it —
        # clone defensively before mutating.
        if logit_bias is not None and len(logit_bias) > 0:
            logits_batch = logits_batch.clone()
            for token_id_str, bias in logit_bias.items():
                token_id = int(token_id_str)
                if 0 <= token_id < logits_batch.shape[1]:
                    # Clamp bias between -100 and 100 per OpenAI API spec
                    clamped_bias = min(100.0, max(-100.0, bias))
                    logits_batch[:, token_id] += clamped_bias

        # Greedy sampling: return argmax when temperature=0
        if temperature == 0 or temperature < 1e-6:
            tokens = logits_batch.argmax(dim=-1)
            log_probs = F.log_softmax(logits_batch, dim=-1)
            logps = log_probs.gather(1, tokens.unsqueeze(1)).squeeze(1)  # [B]
            return tokens, logps
        
        # Apply temperature
        if temperature != 1.0:
            logits_batch = logits_batch / temperature
        
        # Apply logits_processor (e.g. JSON Schema constraints)
        if logits_processor is not None:
            logits_batch = logits_processor(logits_batch)
        
        # Top-k filtering
        if top_k > 0:
            top_k_values, top_k_indices = torch.topk(logits_batch, top_k, dim=-1)
            logits_filtered = torch.full_like(logits_batch, float('-inf'))
            logits_filtered.scatter_(-1, top_k_indices, top_k_values)
            logits_batch = logits_filtered
        
        # Top-p (nucleus) sampling
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits_batch, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Find cutoff position
            cutoff_mask = cumsum_probs <= top_p
            cutoff_mask[:, 0] = True  # Keep at least one token
            
            # Apply mask
            sorted_logits = sorted_logits.masked_fill(~cutoff_mask, float('-inf'))
            
            # Restore original order
            _, restore_indices = torch.sort(sorted_indices, dim=-1)
            logits_batch = torch.gather(sorted_logits, -1, restore_indices)
        
        # Compute probabilities and sample
        probs = F.softmax(logits_batch, dim=-1)
        tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]
        
        # Compute log probabilities
        log_probs = F.log_softmax(logits_batch, dim=-1)
        logps = log_probs.gather(1, tokens.unsqueeze(1)).squeeze(1)  # [B]
        
        return tokens, logps
