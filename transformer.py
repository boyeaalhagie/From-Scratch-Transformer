
# Name: Alhagie Boye
# Class: CSC 4611
# Date: 5/1/2025

import numpy as np
import torch
from layers import Input, Linear, ReLU
from rms_norm import RMSNorm

def shape(batch_size, seq_len, dim):
    return (batch_size, seq_len, dim)

def attention_softmax(x, dim=-1):
      x_max = torch.max(x, dim=dim, keepdim=True).values
      x_exp = torch.exp(x - x_max)
      return x_exp / x_exp.sum(dim=dim, keepdim=True)
    
class MultiHeadAttention:
    def __init__(self, input_layer, embed_dim, num_heads):
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.input = input_layer
        seq_len = input_layer.output_shape[1]

        self.W_q = Linear(shape(1, seq_len, embed_dim), shape(1, seq_len, embed_dim), input_layer)
        self.W_k = Linear(shape(1, seq_len, embed_dim), shape(1, seq_len, embed_dim), input_layer)
        self.W_v = Linear(shape(1, seq_len, embed_dim), shape(1, seq_len, embed_dim), input_layer)
        self.W_o = Linear(shape(1, seq_len, embed_dim), shape(1, seq_len, embed_dim), input_layer)

    def split_heads(self, x):
        B, T, C = x.shape
        return x.reshape(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def combine_heads(self, x):
        B, h, T, d = x.shape
        return x.permute(0, 2, 1, 3).reshape(B, T, h * d)

    def forward(self):
        self.input.forward()
        self.W_q.forward()
        self.W_k.forward()
        self.W_v.forward()

        Q = self.split_heads(self.W_q.outputs)
        K = self.split_heads(self.W_k.outputs)
        V = self.split_heads(self.W_v.outputs)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = attention_softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)

        out = self.combine_heads(context)
        self.input.set(out)
        self.W_o.forward()
        return self.W_o.outputs


class FeedForward:
    def __init__(self, input_layer, embed_dim, hidden_dim):
        seq_len = input_layer.output_shape[1]
        self.input = input_layer

        self.linear1 = Linear(shape(1, seq_len, hidden_dim), shape(1, seq_len, embed_dim), input_layer)
        self.relu = ReLU(self.linear1.output_shape, self.linear1)
        self.linear2 = Linear(shape(1, seq_len, embed_dim), self.linear1.output_shape, self.relu)

    def forward(self):
        self.input.forward()
        self.linear1.forward()
        self.relu.forward()
        self.linear2.forward()
        return self.linear2.outputs


class TransformerBlock:
    def __init__(self, input_layer, embed_dim, hidden_dim, num_heads):
        self.attn = MultiHeadAttention(input_layer, embed_dim, num_heads)

        self.gamma1 = Input(input_layer.output_shape, torch.ones(input_layer.output_shape))
        self.norm1 = RMSNorm(input_layer, self.gamma1)

        self.ff = FeedForward(input_layer, embed_dim, hidden_dim)

        self.gamma2 = Input(input_layer.output_shape, torch.ones(input_layer.output_shape))
        self.norm2 = RMSNorm(input_layer, self.gamma2)

    def forward(self):
        attn_out = self.attn.forward()
        x = attn_out + self.attn.input.outputs

        self.norm1.x.set(x)
        self.norm1.forward()
        norm1_out = self.norm1.outputs

        self.attn.input.set(norm1_out)
        ff_out = self.ff.forward()
        x = ff_out + norm1_out

        self.norm2.x.set(x)
        self.norm2.forward()
        return self.norm2.outputs


class Transformer:
    def __init__(self, vocab_size, max_len, embed_dim, hidden_dim, num_heads, num_layers):
        self.embed_dim = embed_dim
        self.token_embed = Input((vocab_size, embed_dim), torch.randn(vocab_size, embed_dim) * 0.01)
        self.pos_embed = Input((max_len, embed_dim), torch.randn(max_len, embed_dim) * 0.01)

        self.input_layer = Input((1, max_len, embed_dim), torch.zeros((1, max_len, embed_dim)))
        self.blocks = [TransformerBlock(self.input_layer, embed_dim, hidden_dim, num_heads) for _ in range(num_layers)]
        self.output_linear = Linear((1, max_len, vocab_size), self.input_layer.output_shape, self.input_layer)

    def forward(self, input_tokens):
        B, T = input_tokens.shape
        embed = self.token_embed.outputs[input_tokens] + self.pos_embed.outputs[:T]
        self.input_layer.set(embed)

        for block in self.blocks:
            out = block.forward()
            self.input_layer.set(out)

        self.output_linear.forward()
        return self.output_linear.outputs

    def backward_transformer(self):
        self.output_linear.backward()
        for block in reversed(self.blocks):
            block.norm2.backward()
            block.ff.linear2.backward()
            block.ff.relu.backward()
            block.ff.linear1.backward()
            block.norm1.backward()
            block.attn.W_o.backward()
            block.attn.W_v.backward()
            block.attn.W_k.backward()
            block.attn.W_q.backward()

    def parameters(self):
        params = []
        for block in self.blocks:
            params.extend([
                block.attn.W_q.weights, block.attn.W_q.biases,
                block.attn.W_k.weights, block.attn.W_k.biases,
                block.attn.W_v.weights, block.attn.W_v.biases,
                block.attn.W_o.weights, block.attn.W_o.biases,
                block.ff.linear1.weights, block.ff.linear1.biases,
                block.ff.linear2.weights, block.ff.linear2.biases,
                block.norm1.gamma, block.norm2.gamma
            ])
        params.append(self.output_linear.weights)
        params.append(self.output_linear.biases)
        return params

    def zero_grad(self):
        for param in self.parameters():
            param.clear_grad()
            
