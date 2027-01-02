"""Single-thread synthetic proxy for the offline FP64 metric pass, without learned metrics."""
from time import monotonic
import torch
from utils.a173 import runtime
from utils.a175 import evidence, physics
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel


def bench():
    torch.set_num_threads(1)
    x = torch.linspace(-.5,.5,3*256*256).reshape(1,3,256,256)
    for c in evidence.cases()[::3]:
        k = original_motion_kernel(0) if c['task']=='motion_deblur' else None
        op = runtime.p0.operator(c,'cpu',size=256,kernel=k)
        payload,_,_ = runtime.p0.observation(c,x,op=op)
        start = monotonic()
        fp = physics.Physical(op,256)
        check = physics.Evaluation(fp,x,payload,lambda z,y:{})
        setup = monotonic()-start
        start = monotonic()
        for i in range(104):
            check(x*(1+.0001*(i+1)))
        print(c['task'],'setup',setup,'104 evaluations',monotonic()-start,dict(fp.work))


if __name__=='__main__':
    bench()
