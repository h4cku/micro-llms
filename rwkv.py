"""
The most atomic way to train and inference RWKV in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

RWKV (Receptance Weighted Key Value) replaces attention with linear-time recurrence.
@inspired by @karpathy's microGPT and @BlinkDL's RWKV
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

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, (self,), (s * (1 - s),))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t * t,))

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
n_embd = 32  # embedding dimension
n_layer = 2  # number of layers
block_size = 16  # maximum sequence length
matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)
]
vector = lambda n, std=0.08: [Value(random.gauss(0, std)) for _ in range(n)]

state_dict = {
    "wte": matrix(vocab_size, n_embd),
    "wpe": matrix(block_size, n_embd),
    "lm_head": matrix(vocab_size, n_embd),
}
for i in range(n_layer):
    # RWKV time-mixing (replaces attention)
    state_dict[f"layer{i}.tm_time_decay"] = vector(n_embd, std=0.5)  # w (decay)
    state_dict[f"layer{i}.tm_time_first"] = vector(n_embd, std=0.5)  # u (bonus)
    state_dict[f"layer{i}.tm_time_mix_k"] = vector(n_embd, std=0.01)  # μ_k
    state_dict[f"layer{i}.tm_time_mix_v"] = vector(n_embd, std=0.01)  # μ_v
    state_dict[f"layer{i}.tm_time_mix_r"] = vector(n_embd, std=0.01)  # μ_r
    state_dict[f"layer{i}.tm_receptance"] = matrix(n_embd, n_embd)  # R
    state_dict[f"layer{i}.tm_key"] = matrix(n_embd, n_embd)  # K
    state_dict[f"layer{i}.tm_value"] = matrix(n_embd, n_embd)  # V
    state_dict[f"layer{i}.tm_output"] = matrix(n_embd, n_embd)  # output projection
    # RWKV channel-mixing (replaces MLP)
    state_dict[f"layer{i}.cm_time_mix_k"] = vector(
        n_embd, std=0.01
    )  # μ_k for channel mix
    state_dict[f"layer{i}.cm_time_mix_r"] = vector(
        n_embd, std=0.01
    )  # μ_r for channel mix
    state_dict[f"layer{i}.cm_key"] = matrix(4 * n_embd, n_embd)
    state_dict[f"layer{i}.cm_value"] = matrix(n_embd, 4 * n_embd)
    state_dict[f"layer{i}.cm_receptance"] = matrix(n_embd, n_embd)

params = [
    p
    for mat in state_dict.values()
    for row in (mat if isinstance(mat[0], list) else [mat])
    for p in (row if isinstance(row, list) else [row])
]
print(f"num params: {len(params)}")


# Define the model architecture: RWKV with time-mixing and channel-mixing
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


def rwkv(token_id, pos_id, state):
    """
    RWKV forward pass with recurrent state.
    state is a list of (aa, bb, pp) tuples for each layer, where:
    - aa, bb: numerator and denominator accumulators for WKV computation
    - pp: previous token embedding for time-shift mixing
    """
    tok_emb = state_dict["wte"][token_id]  # token embedding
    pos_emb = state_dict["wpe"][pos_id]  # position embedding
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        # Get state for this layer
        aa, bb, pp = state[li]

        # 1) Time-mixing block (RWKV's attention replacement)
        x_residual = x
        x = rmsnorm(x)

        # Time-shift mixing: interpolate between current and previous token
        mu_k = state_dict[f"layer{li}.tm_time_mix_k"]
        mu_v = state_dict[f"layer{li}.tm_time_mix_v"]
        mu_r = state_dict[f"layer{li}.tm_time_mix_r"]
        xk = [mu * p + (1 - mu) * xi for mu, xi, p in zip(mu_k, x, pp)]
        xv = [mu * p + (1 - mu) * xi for mu, xi, p in zip(mu_v, x, pp)]
        xr = [mu * p + (1 - mu) * xi for mu, xi, p in zip(mu_r, x, pp)]

        r = linear(xr, state_dict[f"layer{li}.tm_receptance"])
        r = [ri.sigmoid() for ri in r]  # receptance (gate)
        k = linear(xk, state_dict[f"layer{li}.tm_key"])
        v = linear(xv, state_dict[f"layer{li}.tm_value"])

        # WKV: Weighted Key-Value with time-decay
        w = state_dict[f"layer{li}.tm_time_decay"]  # decay weights
        u = state_dict[f"layer{li}.tm_time_first"]  # bonus weights

        wkv = []
        new_aa = []
        new_bb = []
        for j in range(n_embd):
            # Current contribution (with bonus)
            num = u[j].exp() * k[j] * v[j] + aa[j]
            den = u[j].exp() * k[j] + bb[j]
            wkv.append(num / (den + 1e-8))

            # Update state with decay
            new_aa.append((-w[j]).exp() * aa[j] + k[j] * v[j])
            new_bb.append((-w[j]).exp() * bb[j] + k[j])

        # Update state for this layer
        state[li] = (new_aa, new_bb, x)  # store current x as pp for next token

        # Apply receptance and output projection
        x_tm = [ri * wkvi for ri, wkvi in zip(r, wkv)]
        x_tm = linear(x_tm, state_dict[f"layer{li}.tm_output"])
        x = [a + b for a, b in zip(x_tm, x_residual)]

        # 2) Channel-mixing block (RWKV's FFN replacement)
        x_residual = x
        x = rmsnorm(x)

        # Time-shift mixing for channel mix
        mu_k = state_dict[f"layer{li}.cm_time_mix_k"]
        mu_r = state_dict[f"layer{li}.cm_time_mix_r"]
        _, _, pp = state[li]  # reuse pp from time-mixing
        xk = [mu * p + (1 - mu) * xi for mu, xi, p in zip(mu_k, x, pp)]
        xr = [mu * p + (1 - mu) * xi for mu, xi, p in zip(mu_r, x, pp)]

        r = linear(xr, state_dict[f"layer{li}.cm_receptance"])
        r = [ri.sigmoid() for ri in r]
        k = linear(xk, state_dict[f"layer{li}.cm_key"])
        k = [ki.relu() for ki in k]  # squared ReLU in original, using ReLU here
        k = [ki * ki for ki in k]  # square it
        v = linear(k, state_dict[f"layer{li}.cm_value"])

        x_cm = [ri * vi for ri, vi in zip(r, v)]
        x = [a + b for a, b in zip(x_cm, x_residual)]

    logits = linear(x, state_dict["lm_head"])
    return logits, state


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

    # Initialize RWKV state: for each layer, (aa, bb, pp) where aa/bb are WKV accumulators, pp is previous x
    state = [
        (
            [Value(0.0) for _ in range(n_embd)],
            [Value(0.0) for _ in range(n_embd)],
            [Value(0.0) for _ in range(n_embd)],
        )
        for _ in range(n_layer)
    ]

    # Forward the token sequence through the model, building up the computation graph all the way to the loss.
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits, state = rwkv(token_id, pos_id, state)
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
    # Initialize fresh state for each sample
    state = [
        (
            [Value(0.0) for _ in range(n_embd)],
            [Value(0.0) for _ in range(n_embd)],
            [Value(0.0) for _ in range(n_embd)],
        )
        for _ in range(n_layer)
    ]
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits, state = rwkv(token_id, pos_id, state)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
