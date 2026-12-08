import torch
import triton
import triton.language as tl


@triton.jit
def _markov_projection(x, weights, y, VOCAB: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lanes = tl.arange(0, 16)
    offsets = rows[:, None] * 256 + lanes[None, :]
    acc = tl.full((ROWS, 16), 0, tl.float32)
    for step in tl.static_range(16):
        w = tl.load(weights + offsets + step * 16, rows[:, None] < VOCAB, other=0).to(tl.float32)
        a = tl.load(x + lanes + step * 16).to(tl.float32)
        acc = tl.fma(w, a[None, :], acc)
    # Fold lanes in order to retain the FP32 reference result.
    dot = tl.gather(acc, tl.full((ROWS, 1), 0, tl.int32), axis=1)
    for i in tl.static_range(1, 16):
        dot = dot + tl.gather(acc, tl.full((ROWS, 1), i, tl.int32), axis=1)
    tl.store(y + rows, tl.reshape(dot, (ROWS,)), rows < VOCAB)


def install_markov_projection(markov):
    """Keep the native checkpoint weights when the FP32 reduction matches."""
    head = markov.head
    weight = head.weight
    if weight.dtype != torch.bfloat16 or weight.shape != (129280, 256):
        return False

    def project(x):
        rows = 16
        y = torch.empty((1, weight.size(0)), device=x.device, dtype=torch.float32)
        _markov_projection[(triton.cdiv(weight.size(0), rows),)](
            x, weight, y, weight.size(0), rows, num_warps=4)
        return y

    # cuBLAS can select a different reduction order in another build.
    # Check the active reference path before dropping the expanded matrix.
    reference = weight.float()
    for token in (0, 257, 12927, 129279):
        x = markov.embed.weight[token:token + 1]
        expected = torch.nn.functional.linear(x.float(), reference)
        if not torch.equal(project(x).view(torch.int32), expected.view(torch.int32)):
            head.weight = torch.nn.Parameter(reference, requires_grad=False)
            return False

    def forward(x, full_logits=False):
        if not full_logits:
            x = x[:, -1]
        if x.shape == (1, 256) and x.dtype == torch.bfloat16 and x.is_contiguous():
            return project(x)
        return torch.nn.functional.linear(x.float(), weight.float())

    head.forward = forward
    return True
