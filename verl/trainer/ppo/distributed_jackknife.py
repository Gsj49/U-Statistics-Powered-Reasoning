"""Pool the same prompt statistics over DP ranks before delete-group inference.

Each rank observes complete prompt groups and retains disjoint jackknife groups.
Only the pooled vector is reduced (in bounded FP64 chunks); individual prompt
or delete-group vectors are never gathered or duplicated across GPU ranks.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
from verl.trainer.ppo.jackknife import DeleteGroupJackknife, coefficients, dot64


class DistributedObserver(DeleteGroupJackknife):
    def __init__(self, prototype, total_prompts, groups, responses):
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if total_prompts % self.world or groups % self.world:
            raise ValueError('Prompt and delete-group counts must divide equally across DP ranks')
        self.global_B, self.global_K = total_prompts, groups
        super().__init__(prototype, total_prompts//self.world, groups//self.world,
                         responses, compute_choice=False)

    def gather(self, value):
        if self.world == 1:
            return [value]
        values = [None]*self.world
        dist.all_gather_object(values, value)
        return values

    @torch.no_grad()
    def finalize(self):
        if self.finished or len(self.rows) != self.B or len(self.host) != self.K:
            raise ValueError('Incomplete or repeated distributed observer')
        self.finished = True
        start = time.perf_counter()
        total = torch.zeros(self.host[0].shape, dtype=torch.float64)
        for vector in self.host:
            total.add_(vector)
        # NCCL requires device tensors; Gloo unit tests use CPU tensors.
        device = self.current.device if self.world > 1 and dist.get_backend() == 'nccl' else 'cpu'
        if self.world > 1:
            for start_coord in range(0, total.numel(), 1048576):
                end = min(total.numel(), start_coord+1048576)
                chunk = total[start_coord:end].to(device).clone()
                dist.all_reduce(chunk, op=dist.ReduceOp.SUM)
                total[start_coord:end].copy_(chunk.cpu())
        sq = dot64(total, total)
        gathered_scalars = self.gather(self.scalars.tolist())
        scalars = np.concatenate([np.asarray(x, dtype=np.float64) for x in gathered_scalars])
        sums = scalars.sum(0)
        full = coefficients(self.global_B, sq, *sums, self.r)
        local_leave = []
        for k, vector in enumerate(self.host):
            deleted_sq = sq-2*dot64(total, vector)+dot64(vector, vector)
            c = coefficients(self.global_B-self.size, deleted_sq,
                             *(sums-self.scalars[k]), self.r)
            local_leave.append(dict(group=self.rank*self.K+k, **c,
                                    delta=c['c1raw']-c['c1_unbiased_hat']))
        leave = [row for shard in self.gather(local_leave) for row in shard]
        rows = []
        for rank, shard in enumerate(self.gather(self.rows)):
            rows.extend(dict(row, group=rank*self.K+row['group']) for row in shard)
        if len(rows) != self.global_B or len({x['occurrence_id'] for x in rows}) != self.global_B:
            raise ValueError('Missing or duplicated prompt occurrences across DP ranks')
        mat = np.array([[x['c1_unbiased_hat'], x['delta'], x['c3_unbiased_hat']] for x in leave])
        centered = mat-mat.mean(0)
        cov = (self.global_K-1)/self.global_K*centered.T@centered
        shares = centered[:, 0]**2
        return dict(status='DISTRIBUTED_JACKKNIFE_PASS', B=self.global_B, G=self.r,
            groups=self.global_K, dp_size=self.world, coefficients=full,
            sufficient_stats=dict(sum_vec_sq=sq, sum_sq=float(sums[0]),
                h_sum=float(sums[1]), j_sum=float(sums[2]), count=self.global_B,
                vector_dim=self.current.numel()),
            covariance_order=['c1_debiased','delta','c3_debiased'], covariance=cov.tolist(),
            leave_groups_out=leave, choice=None, prompt_scalars=rows,
            largest_jackknife_variance_share=float(shares.max()/shares.sum()) if shares.sum() else 0.,
            timing=dict(accumulation_s=self.accumulate_seconds, cpu_copy_s=self.copy_seconds,
                        jackknife_finalize_s=time.perf_counter()-start, select_m_s=0.),
            host_group_vector_bytes=sum(v.numel()*v.element_size() for v in self.host),
            host_pooled_vector_bytes=total.numel()*total.element_size(),
            extra_gpu_vector_bytes=self.current.numel()*self.current.element_size() if self.current.is_cuda else 0,
            qualification='Same equal-delete-group covariance after global DP pooling; no extra sampling')
