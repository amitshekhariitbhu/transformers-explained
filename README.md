<p align="center">
    <img alt="Transformers Explained" src="https://github.com/amitshekhariitbhu/transformers-explained/blob/main/assets/banner.png">
</p>

# Transformers Explained

**Transformer architecture explained step by step - the full architecture, every attention variant, positional embeddings, and every layer inside a Transformer.**

---

Prepared and maintained by the **Founder** of Outcome School: [Amit Shekhar](https://x.com/amitiitbhu)

---

**Note: This series will continue to grow as I write more blogs and create more videos on new topics. Keep learning.**

---

# Part 1: The Architecture

We start with the complete picture - every component of the Transformer and how data flows through it. The rest of this guide then zooms into each piece.

---

## Decoding Transformer Architecture

In this blog, we will learn about the Transformer architecture by decoding it piece by piece - understanding what each component does, how they work together, and why this architecture powers every modern Large Language Model (LLM).

We will cover the following:

* Why the Transformer was needed
* The two halves of the architecture
* Tokenization, Embedding, and Positional Encoding
* The Attention Mechanism and Multi-Head Attention
* Feed-Forward Networks, Residual Connections, and Layer Normalization
* How the Encoder and Decoder work
* How data flows through the entire architecture
* The three variants of the Transformer
* Why the Transformer is so powerful

Let's get started: [Decoding Transformer Architecture](https://outcomeschool.com/blog/decoding-transformer-architecture)

---

# Part 2: Attention

Attention is the heart of the Transformer. In this part, we go from the intuition to the exact math, and then through every attention variant used in modern models.

---

## Self Attention in Transformers

In this blog, we will learn about Self Attention in Transformers. We will understand what it is, how it works step by step, and why it is the heart of modern Large Language Models like BERT and GPT.

We will cover the following:

* What is Self Attention?
* Why do we need Self Attention?
* Query, Key, and Value vectors
* Step-by-step working of Self Attention
* A simple example walk-through
* Why Self Attention works so well
* Multi-Head Self Attention
* Where Self Attention is used

Let's get started: [Self Attention in Transformers](https://outcomeschool.com/blog/self-attention-in-transformers)

---

## Math behind Attention - Q, K, and V

In this blog, we will learn about the math behind Attention - Query(Q), Key(K), and Value(V) with a step-by-step numeric example.

We will cover the following:

* The Attention Formula
* Setting Up: From Words to Vectors
* Creating Q, K, and V Matrices
* Computing Attention Scores (Q x K^T)
* Scaling the Scores
* Applying Softmax
* Computing the Final Output (Attention Weights x V)
* Putting It All Together

Let's get started: [Math behind Attention - Q, K, and V](https://outcomeschool.com/blog/math-behind-attention-qkv)

---

## Math behind √dₖ Scaling Factor in Attention

In this blog, we will learn about why we scale the dot product attention by √dₖ in the Transformer architecture with a step-by-step numeric example.

We will cover the following:

* The Attention Formula (Quick Recap)
* What Happens Without Scaling?
* Why Do Dot Products Grow with dₖ?
* Understanding Variance of the Dot Product
* Proving It Step by Step: Variance of the Dot Product is dₖ
* What Large Dot Products Do to Softmax
* Why √dₖ is the Right Scaling Factor
* Seeing It with Real Numbers
* Putting It All Together

Let's get started: [Math behind √dₖ Scaling Factor in Attention](https://outcomeschool.com/blog/scaling-dot-product-attention)

---

## Multi-Head Attention in Transformers

In this blog, we will learn about Multi-Head Attention in Transformers. We will understand what it is, how it works step by step, and why it gives Transformers their power to understand language so well.

We will cover the following:

* What is Multi-Head Attention?
* A quick recap of Self Attention
* Why do we need Multi-Head Attention?
* Step-by-step working of Multi-Head Attention
* A simple example walk-through
* Where Multi-Head Attention is used
* Advantages of Multi-Head Attention

Let's get started: [Multi-Head Attention in Transformers](https://outcomeschool.com/blog/multi-head-attention-in-transformers)

---

## Cross Attention in Transformers

In this blog, we will learn about Cross Attention in Transformers. We will understand what it is, how it works step by step, how it is different from Self Attention, and where it is used.

We will cover the following:

* What is Cross Attention?
* Why do we need Cross Attention?
* Query, Key, and Value in Cross Attention
* Self Attention vs Cross Attention
* Step-by-step working of Cross Attention
* A simple example walk-through
* Where Cross Attention is used
* Importance of Cross Attention

Let's get started: [Cross Attention in Transformers](https://outcomeschool.com/blog/cross-attention-in-transformers)

---

## Causal Masking in Attention

In this blog, we will learn about causal masking in attention.

We will start with the introduction of causal masking, understand the problem of seeing future tokens through an example, and then walk through its implementation to see how masked attention prevents the model from accessing future tokens.

We will cover the following:

* Without Causal Masking
* With Causal Masking
* Implementation of Causal Masking
* The Causal Mask Matrix

Let's get started: [Causal Masking in Attention](https://outcomeschool.com/blog/causal-masking-in-attention)

---

## Grouped Query Attention

In this blog, we will learn about Grouped-Query Attention (GQA) and how it differs from Multi-Head Attention (MHA). We will also learn about Multi-Query Attention (MQA) along the way and see when to use which one.

We will cover the following:

* The Big Picture
* Quick Recap: Multi-Head Attention (MHA)
* The Problem with Multi-Head Attention
* What is Multi-Query Attention (MQA)?
* What is Grouped-Query Attention (GQA)?
* How Grouped-Query Attention Works
* GQA is a Generalization of MHA and MQA
* GQA vs MHA vs MQA
* Real-World Use Cases
* A Note on Terminology
* Uptraining: Converting MHA to GQA
* Quick Summary

Let's get started: [Grouped Query Attention](https://outcomeschool.com/blog/grouped-query-attention)

---

## How does Multi-Head Latent Attention work?

In this blog, we will learn about how Multi-Head Latent Attention works. We will also see why the KV cache becomes a big memory problem, how Multi-Query and Grouped-Query Attention tried to solve it, how MLA compresses keys and values into a small latent vector, the weight-merging trick that keeps it fast, how decoupled RoPE handles position information, and where it works well and where it has trade-offs.

We will cover the following:

* What is attention?
* What is multi-head attention?
* The problem: the KV cache becomes huge
* Earlier fixes: Multi-Query and Grouped-Query Attention
* What is Multi-Head Latent Attention?
* How does MLA work step by step?
* How much memory does MLA save?
* Merging the weights
* The position problem and decoupled RoPE
* MLA in code
* MHA vs MQA vs GQA vs MLA
* Where it works well and where it has trade-offs

Let's get started: [How does Multi-Head Latent Attention work?](https://outcomeschool.com/blog/multi-head-latent-attention-mla)

---

## Decoding Flash Attention in LLMs

In this blog, we will learn about Flash Attention by decoding it piece by piece - understanding why standard attention is slow, what makes Flash Attention fast, how it uses GPU memory cleverly, and why it is used in almost every modern Large Language Model (LLM).

We will cover the following:

* A quick recap of standard attention
* Why standard attention is slow
* How GPU memory actually works (HBM vs SRAM)
* The core idea behind Flash Attention
* Tiling: breaking the work into small blocks
* Online softmax: computing softmax without the full matrix
* Recomputation in the backward pass
* Flash Attention 2
* Flash Attention 3
* Advantages and impact of Flash Attention

Let's get started: [Decoding Flash Attention in LLMs](https://outcomeschool.com/blog/decoding-flash-attention)

---

## How does Linear Attention work?

In this blog, we will learn about how Linear Attention works. We will also see how normal attention works with queries, keys, and values, why it becomes slow on long text, how a small change in the order of multiplication removes that slowness, how Linear Attention becomes a running memory while generating text, what we lose in the process, and how modern versions fix these problems.

We will cover the following:

* What is attention?
* Query, Key, and Value
* How does normal attention work?
* The problem: quadratic cost
* The key idea behind Linear Attention
* What is a feature map?
* How does Linear Attention work?
* Linear Attention as a running memory
* Linear Attention in code
* Normal Attention vs Linear Attention
* What do we lose?
* Modern versions of Linear Attention

Let's get started: [How does Linear Attention work?](https://outcomeschool.com/blog/linear-attention)

---

# Part 3: Position

Attention by itself has no sense of order - it treats a sentence like a bag of tokens. Positional embeddings are how the Transformer knows which token came first.

---

## Positional Embeddings in LLMs

In this article, we will learn about Positional Embeddings in LLMs - how the Transformer gets the position information of every token in the sequence.

Let's get started: [Positional Embeddings in LLMs](https://outcomeschool.substack.com/p/positional-embeddings-in-llms)

---

## What is Positional Encoding in Transformers? Sinusoidal, Learned, RoPE, and ALiBi Explained

In this blog, we will learn about Positional Encoding in Transformers. We will also see why a Transformer cannot see word order on its own, how Sinusoidal Positional Encoding uses waves to mark each position, how Learned Positional Encoding lets the model learn positions by itself, how RoPE rotates the query and the key to capture the distance between tokens, how ALiBi adds a penalty for distance, and when to use which one.

We will cover the following:

* Why does a Transformer need position information?
* What is Positional Encoding?
* Sinusoidal Positional Encoding
* Learned Positional Encoding
* Absolute vs Relative position
* RoPE (Rotary Position Embedding)
* ALiBi (Attention with Linear Biases)
* Comparison of all four

Let's get started: [What is Positional Encoding in Transformers? Sinusoidal, Learned, RoPE, and ALiBi Explained](https://outcomeschool.com/blog/positional-encoding-in-transformers)

---

## Math Behind RoPE (Rotary Position Embedding)

In this blog, we will learn about the math behind Rotary Position Embedding (RoPE) and why it is used in modern Large Language Models.

We will cover the following:

* The Big Picture
* Why a Transformer Needs Position Information
* Older Approaches and Their Problems
* The Core Idea Behind RoPE
* The 2D Rotation Math
* How RoPE Is Applied to Q and K
* Why the Dot Product Captures Relative Position
* A Small Numeric Example
* Real-World Use Cases
* Quick Summary

Let's get started: [Math Behind RoPE (Rotary Position Embedding)](https://outcomeschool.com/blog/math-behind-rope-rotary-position-embedding)

---

## How do LLMs extend their Context Window? Position Interpolation and YaRN Explained

In this blog, we will learn about how LLMs extend their Context Window. We will also see what a Context Window is, why we cannot just give longer text to a model, how RoPE marks positions and why it breaks on long text, how Position Interpolation squeezes positions into the known range, how NTK-aware scaling and YaRN improve on it by treating fast and slow parts differently, and where each approach works well and where it fails.

We will cover the following:

* What is a Context Window?
* Why not just train on long text?
* A quick look at RoPE
* Why does a model fail on longer text?
* Approach 1: Just use bigger positions
* Approach 2: Position Interpolation
* Approach 3: NTK-aware scaling
* Approach 4: YaRN
* Comparison of all approaches

Let's get started: [How do LLMs extend their Context Window? Position Interpolation and YaRN Explained](https://outcomeschool.com/blog/context-window-extension)

---

# Part 4: The Other Layers

Attention gets the fame, but a Transformer block is more than attention. The feed-forward network holds most of the parameters, and normalization keeps the whole thing trainable.

---

## Feed-Forward Networks in LLMs

In this blog, we will learn about Feed-Forward Networks in LLMs - understanding what they are, how they work inside the Transformer architecture, why every Transformer layer needs one, and what role they play in making Large Language Models so powerful.

We will cover the following:

* What is a Feed-Forward Network?
* Understanding Feed-Forward Networks with a Real-World Analogy
* Where Does the Feed-Forward Network Sit in a Transformer?
* How Does a Feed-Forward Network Work - Step by Step
* The Expand-then-Contract Pattern
* Why Does the FFN Expand and Then Contract?
* ReLU and Activation Functions
* What Does the Feed-Forward Network Actually Learn?
* How Much of the Model is the Feed-Forward Network?
* Feed-Forward Networks in Mixture of Experts
* Why Feed-Forward Networks Are So Important

Let's get started: [Feed-Forward Networks in LLMs](https://outcomeschool.com/blog/feed-forward-networks-in-llms)

---

## How does SwiGLU work?

In this blog, we will learn about how SwiGLU works. We will also see where it sits inside a Transformer, what an activation function is, how ReLU, Sigmoid, and Swish work, what a gate and a Gated Linear Unit are, how they join together to make SwiGLU, and why models like LLaMA use it.

We will cover the following:

* Where does SwiGLU live inside an LLM?
* What is a feed-forward network?
* What is an activation function?
* What is ReLU?
* What is Sigmoid?
* What is Swish?
* What is a gate?
* What is a Gated Linear Unit (GLU)?
* Putting it together: SwiGLU = Swish + GLU
* A step-by-step example with numbers
* SwiGLU in code
* Why does SwiGLU work better?
* ReLU vs GELU vs SwiGLU

Let's get started: [How does SwiGLU work?](https://outcomeschool.com/blog/swiglu)

---

## Batch Normalization vs Layer Normalization

In this blog, we are going to learn about Batch Normalization vs Layer Normalization. We will also see how Batch Normalization and Layer Normalization differ from each other and when to use which one.

We will cover the following:

* What is Normalization?
* Why do we need Normalization?
* What is Batch Normalization?
* What is Layer Normalization?
* Batch Normalization vs Layer Normalization
* When to use which one?

Let's get started: [Batch Normalization vs Layer Normalization](https://outcomeschool.com/blog/batch-normalization-vs-layer-normalization)

---

## RMSNorm (Root Mean Square Layer Normalization)

In this blog, we will learn about RMSNorm, a faster and simpler alternative to Layer Normalization that powers most modern Large Language Models like Llama, Mistral, Gemma, Qwen, PaLM, and DeepSeek.

We will cover the following:

* Why normalization is needed in deep networks
* A quick recap of Layer Normalization (LayerNorm)
* What RMSNorm is and how it works
* The math behind RMSNorm with a concrete numeric example
* LayerNorm vs RMSNorm - the key differences
* Why modern LLMs prefer RMSNorm
* A code example
* Where RMSNorm fits in a Transformer
* Quick Summary

Let's get started: [RMSNorm (Root Mean Square Layer Normalization)](https://outcomeschool.com/blog/rmsnorm-root-mean-square-layer-normalization)

---

# Part 5: Variants

The same core architecture stretches far beyond plain text models. Here are three variants you will meet: sparse expert models, Transformers for images, and Looped Transformers that reuse the same layers again and again.

---

## Mixture of Experts Explained

In this blog, we will learn about the Mixture of Experts (MoE) architecture - understanding what experts are, how the router picks them, why MoE makes large models faster and cheaper, and why it powers many of today's most powerful Large Language Models (LLMs).

We will cover the following:

* Why Mixture of Experts was needed
* What an "expert" really means
* The router and how it picks experts
* Where MoE sits inside a Transformer
* Sparse activation and why it saves compute
* Load balancing across experts
* Advantages and challenges of MoE
* Why MoE powers many modern LLMs

Let's get started: [Mixture of Experts Explained](https://outcomeschool.com/blog/mixture-of-experts)

---

## Decoding Vision Transformer (ViT)

In this blog, we will learn about the Vision Transformer (ViT) by decoding how it splits an image into patches, turns those patches into tokens, and processes them with a transformer to classify the image.

We will cover the following:

* The Big Picture
* Decoding Step 1: Splitting the Image into Patches
* Decoding Step 2: Patch Embedding
* Decoding Step 3: The CLS Token
* Decoding Step 4: Position Embeddings
* Decoding Step 5: The Transformer Encoder
* Decoding Step 6: The Classification Head
* Putting It All Together
* ViT vs CNN
* Quick Summary

Let's get started: [Decoding Vision Transformer (ViT)](https://outcomeschool.com/blog/decoding-vision-transformer-vit)

---

## What is a Looped Transformer and How Does It Work?

In this blog, we will learn about what a Looped Transformer is and how it works. We will also see how a normal Transformer works and why stacking more layers is costly, how looping the same layers gives the model more thinking steps, how the model keeps the original question in mind while looping, how it decides how many times to loop, how it thinks without writing words, and where it works well and where it fails.

We will cover the following:

* A quick look at how a normal Transformer works
* The problem with stacking more and more layers
* What is a Looped Transformer?
* How does a Looped Transformer work?
* Keeping the original question in mind
* How many times should we loop?
* Thinking without writing words
* Advantages and disadvantages
* Normal Transformer vs Looped Transformer

Let's get started: [What is a Looped Transformer and How Does It Work?](https://outcomeschool.com/blog/looped-transformer)

---

## More blogs and videos coming soon!

### License
```
   Copyright (C) 2026 Outcome School

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
