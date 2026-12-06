"""Global32/64: exact 9:3:4 depths each update, exact 4:6 kinds each five updates."""
import torch
from .observed_balanced64 import BalancedSourceSampler

# Chunk counts by source (VGGT, ARKit, GT). Each cycle sums to (36,12,16),
# objects to (54,18,24), preserving 9:3:4 independently for both kinds.
CHUNK_SOURCE_CYCLE = ((7,3,3),(7,2,4),(7,2,3),(7,3,3),(8,2,3))


def kind_quota(step, global_batch=32):
    if global_batch not in (32,64):raise ValueError("Expected global batch32 or64")
    chunks = sum(CHUNK_SOURCE_CYCLE[step % 5]) * (global_batch//32)
    return global_batch-chunks, chunks


class BBox12SourceSampler(BalancedSourceSampler):
    def __iter__(self):
        if self.idx % self.local_batch:
            raise ValueError('Resume must be at optimizer batch boundary')
        steps = len(self.dataset)//self.global_batch
        scale = self.global_batch//32
        if steps % 5:
            raise ValueError('Epoch must contain complete five-update cycles')
        seq = []
        for kind, per_cycle in ((0,96),(1,64)):
            needed = steps//5*per_cycle*scale
            values = []
            g = torch.Generator().manual_seed(self.seed+self.epoch*1000000007+kind*9173)
            pool = self.dataset.kind_indices[kind]
            while len(values) < needed:
                values.extend(pool[i] for i in torch.randperm(len(pool),generator=g).tolist())
            seq.append(values)
        start = self.idx//self.local_batch
        offsets = [sum(kind_quota(b,self.global_batch)[k] for b in range(start)) for k in (0,1)]
        for batch in range(start,steps):
            g = torch.Generator().manual_seed((self.seed+self.epoch*1000000007+batch*1000003) % (2**63-1))
            chunks = tuple(scale*c for c in CHUNK_SOURCE_CYCLE[batch % 5])
            tickets = []
            for kind in (0,1):
                quotas = chunks if kind else tuple(q-c for q,c in zip(self.quota,chunks))
                sources = torch.repeat_interleave(torch.arange(3),torch.tensor(quotas))
                sources = sources[torch.randperm(len(sources),generator=g)]
                for i,source in enumerate(sources):
                    drop = bool(torch.rand((),generator=g) < self.dataset.mesh_drop_probability)
                    tickets.append((seq[kind][offsets[kind]+i],int(source),drop))
                offsets[kind] += len(sources)
            perm = torch.randperm(self.global_batch,generator=g).tolist()
            for i in range(self.local_batch):
                yield tickets[perm[self.rank*self.local_batch+i]]
