"""Single-rank delete-group statistics; no training mutations.

Groups contain prompt *draws*, not responses. Repeated source prompts must
have independent rollouts and unique occurrence IDs. The jackknife estimates
the uncertainty of the full probe, not that of one group or an average of
independent probes. Its statistical accuracy is approximate.
"""
import math
import time

import numpy as np
import torch




def coefficients(n, sum_vec_sq, q_sq_sum, h_sum, j_sum, r):
    from verl.trainer.ppo.joint_probe import apply_unbiased_c_correction
    if n < 2 or r < 3:
        raise ValueError('Insufficient prompt/response counts')
    c0 = (sum_vec_sq-q_sq_sum)/(n*(n-1))
    raw = dict(c0=c0,c1raw=q_sq_sum/n-c0,c2raw=h_sum/n,c3raw=j_sum/n)
    return dict(**raw, **apply_unbiased_c_correction(group_size=r,c0_tilde_hat=c0,
                c1_raw_hat=raw['c1raw'],c2_hat=raw['c2raw'],c3_hat=raw['c3raw']))


def dot64(x, y, chunk=1048576):
    # Bounded FP64 temporaries, never duplicate the entire K x P array in FP64.
    return math.fsum(float(torch.dot(x[i:i+chunk].double(),y[i:i+chunk].double()))
                     for i in range(0,x.numel(),chunk))


class DeleteGroupJackknife:
    def __init__(self, prototype, total_prompts=128, groups=16, responses=32, compute_choice=False):
        if groups < 3 or total_prompts % groups or responses < 3:
            raise ValueError('Need equal-sized >=3 groups and r>=3')
        if compute_choice:
            raise ValueError('Use allocation_rules.choose after computing the jackknife')
        self.compute_choice = False
        self.B,self.K,self.r = total_prompts,groups,responses
        self.size = total_prompts//groups
        self.current = torch.zeros_like(prototype)
        self.host = []
        self.scalars = np.zeros((groups,3),dtype=np.float64)
        self.rows = []
        self.ids = set()
        self.copy_seconds = 0.
        self.accumulate_seconds = 0.
        self.finished = False

    @torch.no_grad()
    def add_prompt(self, occurrence_id, q, rewards, diag, *, q_sq=None):
        if self.finished or occurrence_id in self.ids or len(self.rows) >= self.B:
            raise ValueError('Duplicate occurrence or invalid observer lifecycle')
        z,d = np.asarray(rewards,dtype=np.float64),np.asarray(diag,dtype=np.float64)
        if z.shape != (self.r,) or d.shape != z.shape or not np.isfinite(z).all() or not np.isfinite(d).all():
            raise ValueError('Invalid reward/score-norm vector')
        if q.shape != self.current.shape or not torch.isfinite(q).all():
            raise ValueError('Invalid parameter vector geometry')
        start=time.perf_counter()
        adv=(z-z.mean())*self.r/(self.r-1)
        # The single-score collector already computed this norm on exactly q.
        # Reuse its FP32 result: one fewer full-vector dot and a common input
        # for the production and observer FP64 scalar sums. Direct callers
        # retain the original computation.
        q2=float(torch.dot(q,q)) if q_sq is None else float(q_sq)
        if not math.isfinite(q2) or q2 < 0:
            raise ValueError('Invalid squared prompt-gradient norm')
        h=(float(np.dot(adv**2,d))-self.r*q2)/(self.r-1)
        j=float(z.var(ddof=1)*d.mean()+q2)
        t=(self.r-1)**2/((self.r-1)**2+1)*(q2-h/self.r)
        delta=q2-t
        slot=len(self.rows)//self.size
        self.scalars[slot] += (q2,h,j)
        self.current.add_(q)
        if q.is_cuda: torch.cuda.synchronize(q.device)
        self.accumulate_seconds += time.perf_counter()-start
        self.rows.append(dict(occurrence_id=occurrence_id,group=slot,q_sq=q2,H=h,J=j,T=t,delta=delta))
        self.ids.add(occurrence_id)
        if len(self.rows)%self.size == 0:
            start=time.perf_counter()
            # CPU copy is deliberately blocking so it is included in measured time.
            self.host.append(self.current.to('cpu',copy=True))
            self.current.zero_()
            if q.is_cuda: torch.cuda.synchronize(q.device)
            self.copy_seconds += time.perf_counter()-start

    @torch.no_grad()
    def finalize(self):
        if self.finished or len(self.rows)!=self.B or len(self.host)!=self.K:
            raise ValueError('Incomplete or repeated jackknife finalization')
        self.finished=True
        start=time.perf_counter()
        # One FP64 pooled vector gives stable cross-group dot products. This
        # costs 8P bytes in addition to the 4KP-byte host group vectors.
        total=torch.zeros(self.host[0].shape,dtype=torch.float64)
        for vector in self.host: total.add_(vector)
        sq=dot64(total,total)
        sums=self.scalars.sum(0)
        full=coefficients(self.B,sq,*sums,self.r)
        leave=[]
        for k,vector in enumerate(self.host):
            deleted_sq=sq-2*dot64(total,vector)+dot64(vector,vector)
            c=coefficients(self.B-self.size,deleted_sq,*(sums-self.scalars[k]),self.r)
            leave.append(dict(group=k,**c,delta=c['c1raw']-c['c1_unbiased_hat']))
        mat=np.array([[x['c1_unbiased_hat'],x['delta'],x['c3_unbiased_hat']] for x in leave])
        centered=mat-mat.mean(0)
        cov=(self.K-1)/self.K*centered.T@centered
        numerical=time.perf_counter()-start
        start=time.perf_counter()
        choice=None
        selection=time.perf_counter()-start
        shares=centered[:,0]**2
        return dict(status='JACKKNIFE_STATISTICS_PASS',B=self.B,G=self.r,groups=self.K,
                    coefficients=full,covariance_order=['c1_debiased','delta','c3_debiased'],
                    covariance=cov.tolist(),leave_groups_out=leave,choice=choice,
                    prompt_scalars=self.rows,
                    largest_jackknife_variance_share=float(shares.max()/shares.sum()) if shares.sum() else 0.,
                    timing=dict(accumulation_s=self.accumulate_seconds,cpu_copy_s=self.copy_seconds,
                                jackknife_finalize_s=numerical,select_m_s=selection),
                    host_group_vector_bytes=sum(v.numel()*v.element_size() for v in self.host),
                    host_pooled_vector_bytes=total.numel()*total.element_size(),
                    extra_gpu_vector_bytes=self.current.numel()*self.current.element_size() if self.current.is_cuda else 0,
                    qualification='Equal delete-group covariance of corrected moment estimates')
