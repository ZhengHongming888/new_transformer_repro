"""Phase 1 / Experiment 01: Token Embedding and nn.Linear.

Goal: confirm the tensor shapes and the math behind the two building blocks
used everywhere in a Transformer before writing any attention code.

    tokens [B, T]  --Embedding-->  x [B, T, C]  --Linear(C, 16)-->  y [B, T, 16]

    Embedding : x[b, t, :] = E[token_id[b, t], :]   (a row lookup, not a matmul)
    Linear    : y = x @ W.T + b,  with W stored as [out_features, in_features]
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

# =================================
# 1. Define model dimensions
# =================================
B = 2
T = 4
C = 8
vocab_size = 100

# =================================
# 2. Input Token IDs
# =================================
tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
])
print("Input:", tokens.shape)

# =================================
# 3. Token Embedding
# =================================
embedding = nn.Embedding(vocab_size, C)
x = embedding(tokens)
print("Embedding:", x.shape)

# =================================
# 4. Linear Projection
# =================================
linear = nn.Linear(C, 16)
y = linear(x)
print("Linear:", y.shape)

# =================================
# 5. Inspect Weights
# =================================
print()
print("Embedding Weight:", embedding.weight.shape)
print("Linear Weight:", linear.weight.shape)
print("Linear Bias:", linear.bias.shape)

# =================================
# 6. Matrix Multiplication
# =================================
print()
print("Input X[0,0]:", x[0, 0])
print("Output Y[0,0]:", y[0, 0])

# =================================
# 7. Verify the math by hand
# =================================
# Embedding is a lookup: row token_id of the weight matrix
emb_manual = embedding.weight[tokens]
assert torch.equal(x, emb_manual)
assert torch.equal(x[0, 0], embedding.weight[10])

# Linear is y = x W^T + b
y_manual = x @ linear.weight.T + linear.bias
assert torch.allclose(y, y_manual, atol=1e-6)

# Linear only changes the last dimension
assert x.shape == (B, T, C)
assert y.shape == (B, T, 16)
assert embedding.weight.shape == (vocab_size, C)
assert linear.weight.shape == (16, C)

# Parameter counts
emb_params = sum(p.numel() for p in embedding.parameters())
lin_params = sum(p.numel() for p in linear.parameters())
print()
print(f"Embedding params: {emb_params} = {vocab_size} x {C}")
print(f"Linear params:    {lin_params} = {C} x 16 + 16")
print(f"Linear FLOPs:     {2 * B * T * C * 16} = 2 x B*T x C_in x C_out")

# =================================
# 8. Knowledge check from the plan
# =================================
q1 = embedding(torch.randint(0, vocab_size, (4, T))).shape
q2 = nn.Linear(8, 32)(x).shape
q3 = nn.Linear(8, 16).weight.shape
print()
print("Q1 batch 2 -> 4, Embedding output:", list(q1))
print("Q2 nn.Linear(8, 32) on [2, 4, 8]: ", list(q2))
print("Q3 nn.Linear(8, 16) weight shape: ", list(q3))
assert list(q1) == [4, 4, 8] and list(q2) == [2, 4, 32] and list(q3) == [16, 8]

print()
print("EXP01 PASS: embedding lookup and y = xW^T + b verified")
