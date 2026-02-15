"""
The most atomic way to train and inference Llama in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

Llama uses RoPE (Rotary Position Embeddings), RMSNorm, SwiGLU, and Grouped-Query Attention.
@inspired by @karpathy's microGPT and Meta's Llama architecture
"""

import os  # os.path.exists
import math  # math.log, math.exp, math.cos, math.sin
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
        # SiLU/Swish: x * sigmoid(x)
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
n_head = 4  # number of query heads
n_kv_head = 2  # number of key/value heads (for Grouped-Query Attention)
n_layer = 1  # number of layers
block_size = 16  # maximum sequence length
head_dim = n_embd // n_head  # dimension of each head
assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"
n_rep = n_head // n_kv_head  # number of times to repeat each KV head

matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)
]
state_dict = {"wte": matrix(vocab_size, n_embd), "lm_head": matrix(vocab_size, n_embd)}

for i in range(n_layer):
    state_dict[f"layer{i}.attn_wq"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wk"] = matrix(
        n_kv_head * head_dim, n_embd
    )  # GQA: fewer KV heads
    state_dict[f"layer{i}.attn_wv"] = matrix(
        n_kv_head * head_dim, n_embd
    )  # GQA: fewer KV heads
    state_dict[f"layer{i}.attn_wo"] = matrix(n_embd, n_embd)
    # SwiGLU FFN: uses 3 projections (gate, up, down)
    state_dict[f"layer{i}.ffn_gate"] = matrix(4 * n_embd, n_embd)
    state_dict[f"layer{i}.ffn_up"] = matrix(4 * n_embd, n_embd)
    state_dict[f"layer{i}.ffn_down"] = matrix(n_embd, 4 * n_embd)

params = [
    p for mat in state_dict.values() for row in mat for p in row
]  # flatten params into a single list[Value]
print(f"num params: {len(params)}")


# Define the model architecture: Llama with RoPE, RMSNorm, SwiGLU, and GQA
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    """RMSNorm: normalize by root mean square"""
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def apply_rope(q_or_k, pos_id, head_dim):
    """
    Apply Rotary Position Embeddings (RoPE) to query or key vectors.
    RoPE rotates pairs of dimensions by angles that depend on position.
    """
    result = []
    for i in range(0, head_dim, 2):
        # Compute rotation angle for this dimension pair
        theta = pos_id / (10000 ** (i / head_dim))
        cos_theta = Value(math.cos(theta))
        sin_theta = Value(math.sin(theta))

        # Rotate the pair (x[i], x[i+1])
        x0, x1 = q_or_k[i], q_or_k[i + 1]
        result.append(x0 * cos_theta - x1 * sin_theta)
        result.append(x0 * sin_theta + x1 * cos_theta)
    return result


def repeat_kv(kv, n_rep):
    """Repeat key or value heads n_rep times for Grouped-Query Attention"""
    if n_rep == 1:
        return kv
    return [kv[i // n_rep] for i in range(len(kv) * n_rep)]


def llama(token_id, pos_id, keys, values):
    """Llama forward pass with RoPE, RMSNorm, SwiGLU, and Grouped-Query Attention"""
    tok_emb = state_dict["wte"][token_id]  # token embedding
    x = rmsnorm(tok_emb)  # pre-normalization

    for li in range(n_layer):
        # 1) Multi-head attention with Grouped-Query Attention (GQA) and RoPE
        x_residual = x
        x = rmsnorm(x)

        q = linear(x, state_dict[f"layer{li}.attn_wq"])
        k = linear(x, state_dict[f"layer{li}.attn_wk"])
        v = linear(x, state_dict[f"layer{li}.attn_wv"])

        # Split into heads and apply RoPE to Q and K
        q_heads = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs : hs + head_dim]
            q_h_rope = apply_rope(q_h, pos_id, head_dim)
            q_heads.append(q_h_rope)

        k_heads = []
        for h in range(n_kv_head):
            hs = h * head_dim
            k_h = k[hs : hs + head_dim]
            k_h_rope = apply_rope(k_h, pos_id, head_dim)
            k_heads.append(k_h_rope)

        v_heads = []
        for h in range(n_kv_head):
            hs = h * head_dim
            v_h = v[hs : hs + head_dim]
            v_heads.append(v_h)

        keys[li].append(k_heads)
        values[li].append(v_heads)

        # Compute attention for each query head
        x_attn = []
        for h in range(n_head):
            q_h = q_heads[h]
            # For GQA: map query head to its corresponding KV head group
            kv_head_idx = h // n_rep

            # Get all past keys and values for this KV head
            k_h_all = [k_t[kv_head_idx] for k_t in keys[li]]
            v_h_all = [v_t[kv_head_idx] for v_t in values[li]]

            # Compute attention scores
            attn_logits = [
                sum(q_h[j] * k_h_all[t][j] for j in range(head_dim)) / (head_dim**0.5)
                for t in range(len(k_h_all))
            ]
            attn_weights = softmax(attn_logits)

            # Compute weighted sum of values
            head_out = [
                sum(attn_weights[t] * v_h_all[t][j] for t in range(len(v_h_all)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)

        x = linear(x_attn, state_dict[f"layer{li}.attn_wo"])
        x = [a + b for a, b in zip(x, x_residual)]

        # 2) SwiGLU Feed-Forward Network
        x_residual = x
        x = rmsnorm(x)

        # SwiGLU: SiLU(gate) * up, then project down
        gate = linear(x, state_dict[f"layer{li}.ffn_gate"])
        up = linear(x, state_dict[f"layer{li}.ffn_up"])

        # Apply SiLU to gate and multiply with up
        swiglu = [gate[i].silu() * up[i] for i in range(len(gate))]

        x = linear(swiglu, state_dict[f"layer{li}.ffn_down"])
        x = [a + b for a, b in zip(x, x_residual)]

    x = rmsnorm(x)  # final normalization
    logits = linear(x, state_dict["lm_head"])
    return logits


# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params)  # first moment buffer
v = [0.0] * len(params)  # second moment buffer

# Repeat in sequence
num_steps = 1000  # number of training steps
for step in range(num_steps):

    # Take single document, tokenize it, surround it with BOS special token on both sides
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    # Forward the token sequence through the model, building up the computation graph all the way to the loss.
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = llama(token_id, pos_id, keys, values)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
    loss = (1 / n) * sum(
        losses
    )  # final average loss over the document sequence. May yours be low.

    # Backward the loss, calculating the gradients with respect to all model parameters.
    loss.backward()

    # Adam optimizer update: update the model parameters based on the corresponding gradients.
    lr_t = learning_rate * (1 - step / num_steps)  # linear learning rate decay
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad**2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat**0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}")

# Inference: may the model babble back to us
temperature = 0.5  # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits = llama(token_id, pos_id, keys, values)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
