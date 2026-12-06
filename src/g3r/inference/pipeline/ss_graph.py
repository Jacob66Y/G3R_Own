"""CUDA-graph velocity evaluation with the original RK2 arithmetic unchanged."""
import torch
import numpy as np


class GraphVelocity:
    def __init__(self, model, positive, negative, guidance, example):
        self.x = example.clone()
        self.t = torch.full((len(example),), 750., device='cuda')
        self.model, self.positive, self.negative, self.guidance = model, positive, negative, guidance
        # The legacy embedder computes these constants on CPU and transfers
        # them on every call. Preserve its CPU arithmetic exactly, but move
        # the immutable constants before capture (host copies cannot capture).
        embedder = model.t_embedder
        original_embedding = embedder.timestep_embedding
        dimension = embedder.frequency_embedding_size
        half = dimension // 2
        frequencies = torch.exp(-np.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(self.t.device)
        # CUDA graphs retain addresses, not ownership of external tensors.
        # Keep this constant alive for every replay after __init__ returns.
        self.frequencies = frequencies
        def embedding(t, dim, max_period=10000):
            assert dim == dimension and max_period == 10000
            args = t[:, None].float() * frequencies[None]
            result = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                result = torch.cat([result, torch.zeros_like(result[:, :1])], dim=-1)
            return result
        expected = self.forward().clone()
        stream = torch.cuda.Stream()
        self.capture_stream = stream
        stream.wait_stream(torch.cuda.current_stream())
        embedder.timestep_embedding = embedding
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            # A distinct capture stream also gives cuBLAS a distinct workspace;
            # graphs replayed concurrently must not share that scratch memory.
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.forward()
        finally:
            embedder.timestep_embedding = original_embedding
        self.graph.replay()
        assert torch.equal(expected, self.output), 'CUDA graph changes SS velocity'
        # Check that time remains an input, not a captured constant.
        self.t.fill_(330.)
        expected = self.forward().clone()
        self.graph.replay()
        assert torch.equal(expected, self.output), 'CUDA graph changes time conditioning'

    def forward(self):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            value = self.model(self.x, self.t, self.positive).float()
            if self.guidance != 1:
                negative = self.model(self.x, self.t, self.negative).float()
                value = negative + self.guidance * (value - negative)
        return value

    def __call__(self, x, t):
        self.x.copy_(x)
        self.t.fill_(t * 1000)
        self.graph.replay()
        # RK2 keeps k1 alive while computing k2; never return a reused buffer.
        return self.output.clone()
