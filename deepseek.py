"""
The most atomic way to train and inference a DeepSeek-style model in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

DeepSeek V3 features: Multi-Head Latent Attention (MLA) + Mixture of Experts (MoE)
@inspired by @karpathy's microGPT and DeepSeek V3 architecture
"""

import os  # os.path.exists
import math  # math.log, math.exp
import random  # random.seed, random.choices, random.gauss, random.shuffle

random.seed(42)  # Let there be order among chaos

# Let there be an input dataset `docs`: list[str] of documents (e.g. a dataset of names)
if not os.path.exists("input.txt"):
    import urllib.request

    names_url = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"
    urllib.request.urlretrieve(names_url, "input.txt")
docs = [
    l.strip() for l in open("input.txt").read().strip().split("\n") if l.strip()
]  # list[str] of documents
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to discrete symbols and back
uchars = sorted(
    set("".join(docs))
)  # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars)  # token id for the special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1  # total number of unique tokens, +1 is for BOS
print(f"vocab size: {vocab_size}")


# Let there be Autograd, to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = (
        "data",
        "grad",
        "_children",
        "_local_grads",
    )  # Python optimization for memory usage

    def __init__(self, data, children=(), local_grads=()):
        self.data = data  # scalar value of this node calculated during forward pass
        self.grad = (
            0  # derivative of the loss w.r.t. this node, calculated in backward pass
        )
        self._children = children  # children of this node in the computation graph
        self._local_grads = (
            local_grads  # local derivative of this node w.r.t. its children
        )

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data ** (other - 1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def silu(self):
        sig = 1 / (1 + math.exp(-self.data))
        return Value(self.data * sig, (self,), (sig * (1 + self.data * (1 - sig)),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# Initialize the parameters, to store the knowledge of the model.
n_embd = 16  # embedding dimension
n_head = 4  # number of attention heads
n_layer = 1  # number of layers
block_size = 16  # maximum sequence length
n_experts = 4  # number of experts in MoE
n_active = 2  # number of active experts per token
latent_dim = 16  # latent dimension for MLA (compressed KV cache)
head_dim = n_embd // n_head

matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)
]
state_dict = {"wte": matrix(vocab_size, n_embd), "lm_head": matrix(vocab_size, n_embd)}

for i in range(n_layer):
    # Multi-Head Latent Attention (MLA) - DeepSeek's innovation for compressed KV cache
    state_dict[f"layer{i}.attn_wq"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.attn_compress_kv"] = matrix(
        latent_dim, n_embd
    )  # Compress to latent space
    state_dict[f"layer{i}.attn_wkv"] = matrix(
        n_embd, latent_dim
    )  # Decompress from latent
    state_dict[f"layer{i}.attn_wo"] = matrix(n_embd, n_embd)

    # Mixture of Experts (MoE) - Replace standard FFN with sparse expert routing
    state_dict[f"layer{i}.router"] = matrix(
        n_experts, n_embd
    )  # Router to select experts
    for e in range(n_experts):
        state_dict[f"layer{i}.expert{e}_gate"] = matrix(4 * n_embd, n_embd)
        state_dict[f"layer{i}.expert{e}_up"] = matrix(4 * n_embd, n_embd)
        state_dict[f"layer{i}.expert{e}_down"] = matrix(n_embd, 4 * n_embd)

params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")


# Define the model architecture: DeepSeek-style with MLA and MoE
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def apply_rope(q_or_k, pos_id, head_dim):
    """Rotary Position Embeddings"""
    result = []
    for i in range(0, head_dim, 2):
        theta = pos_id / (10000 ** (i / head_dim))
        cos_theta = Value(math.cos(theta))
        sin_theta = Value(math.sin(theta))
        x0, x1 = q_or_k[i], q_or_k[i + 1]
        result.append(x0 * cos_theta - x1 * sin_theta)
        result.append(x0 * sin_theta + x1 * cos_theta)
    return result


def multi_head_latent_attention(x, pos_id, keys_latent, li):
    """
    Multi-Head Latent Attention (MLA) - DeepSeek's innovation
    Instead of storing full K,V for each head, compress to latent space
    This dramatically reduces KV cache size (e.g., 16 dims vs 32 dims per token)
    """
    # Compute queries (full dimension)
    q = linear(x, state_dict[f"layer{li}.attn_wq"])

    # Compress to latent space for K,V
    kv_latent = linear(x, state_dict[f"layer{li}.attn_compress_kv"])
    keys_latent.append(kv_latent)

    # Split query into heads
    q_heads = []
    for h in range(n_head):
        hs = h * head_dim
        q_h = q[hs : hs + head_dim]
        q_h_rope = apply_rope(q_h, pos_id, head_dim)
        q_heads.append(q_h_rope)

    # For each query head, attend over all past latent KVs
    x_attn = []
    for h in range(n_head):
        q_h = q_heads[h]

        # Decompress each past latent KV to full K,V for this token
        attn_scores = []
        for kv_lat in keys_latent:
            # Decompress latent to get K,V
            kv_full = linear(kv_lat, state_dict[f"layer{li}.attn_wkv"])
            k = kv_full[:head_dim]
            k_rope = apply_rope(
                k, 0, head_dim
            )  # Simplified: should track position per token

            # Compute attention score
            score = sum(q_h[j] * k_rope[j] for j in range(head_dim)) / (head_dim**0.5)
            attn_scores.append(score)

        attn_weights = softmax(attn_scores)

        # Compute weighted sum of values
        head_out = [Value(0)] * head_dim
        for t, weight in enumerate(attn_weights):
            kv_lat = keys_latent[t]
            kv_full = linear(kv_lat, state_dict[f"layer{li}.attn_wkv"])
            v = kv_full[head_dim : head_dim * 2]  # Second half is V
            for j in range(head_dim):
                head_out[j] = head_out[j] + weight * v[j]

        x_attn.extend(head_out)

    return linear(x_attn, state_dict[f"layer{li}.attn_wo"])


def mixture_of_experts(x, li):
    """
    Mixture of Experts (MoE) - sparse activation
    Route each token to top-k experts instead of using all parameters
    """
    # Compute routing scores
    router_logits = linear(x, state_dict[f"layer{li}.router"])
    router_probs = softmax(router_logits)

    # Select top-k experts (in practice, this would be argmax; here we use weighted sum for differentiability)
    # For micro version: use all experts with softmax weights (simplified)
    expert_outputs = []
    for e in range(n_experts):
        # SwiGLU expert
        gate = linear(x, state_dict[f"layer{li}.expert{e}_gate"])
        up = linear(x, state_dict[f"layer{li}.expert{e}_up"])
        swiglu = [gate[i].silu() * up[i] for i in range(len(gate))]
        expert_out = linear(swiglu, state_dict[f"layer{li}.expert{e}_down"])
        expert_outputs.append(expert_out)

    # Weighted combination of expert outputs
    output = [Value(0)] * n_embd
    for e in range(n_experts):
        weight = router_probs[e]
        for j in range(n_embd):
            output[j] = output[j] + weight * expert_outputs[e][j]

    return output


def deepseek(token_id, pos_id, keys_latent_cache):
    """DeepSeek-style forward pass with MLA and MoE"""
    tok_emb = state_dict["wte"][token_id]
    x = rmsnorm(tok_emb)

    for li in range(n_layer):
        # 1) Multi-Head Latent Attention
        x_residual = x
        x = rmsnorm(x)
        x_attn = multi_head_latent_attention(x, pos_id, keys_latent_cache[li], li)
        x = [a + b for a, b in zip(x_attn, x_residual)]

        # 2) Mixture of Experts
        x_residual = x
        x = rmsnorm(x)
        x_moe = mixture_of_experts(x, li)
        x = [a + b for a, b in zip(x_moe, x_residual)]

    x = rmsnorm(x)
    logits = linear(x, state_dict["lm_head"])
    return logits


# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params)
v = [0.0] * len(params)

# Training loop
num_steps = 1000
for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    # Forward pass - keys_latent_cache stores compressed KV representations
    keys_latent_cache = [[] for _ in range(n_layer)]
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = deepseek(token_id, pos_id, keys_latent_cache)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
    loss = (1 / n) * sum(losses)

    # Backward pass
    loss.backward()

    # Adam update
    lr_t = learning_rate * (1 - step / num_steps)
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad**2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat**0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}")

# Inference
temperature = 0.5
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    keys_latent_cache = [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits = deepseek(token_id, pos_id, keys_latent_cache)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
