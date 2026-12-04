"""Nonlinear bounded Gauss-Newton iterations with matrix-free inner LSQR."""
import numpy as np
from scipy.sparse.linalg import lsqr
from ..model.slowness import fields
from ..gradients.ray_sensitivity import ray_matrix

def run(objective,a,config,evaluate,record):
    settings=config['optimizer'];a=a.ravel().copy();last=None
    for iteration in range(1,settings['max_iterations']+1):
        r,J,metrics=objective.linearize(a,config['lsqr']['sensitivity'])
        gradient=2*J.rmatvec(r)
        if np.max(np.abs(gradient))<=settings['gradient_tolerance']:return 'Gradient tolerance reached'
        # Rebuild curved rays and voxel lengths at each nonlinear linearization.
        event,hypothesis,_=objective.contexts[0]
        s,_=fields(a,objective.grid);tape=objective.forward.field(s,hypothesis.xyz)
        matrix,paths=ray_matrix(objective.forward,tape,event,hypothesis,config['rays'])
        objective.last_ray_diagnostics=dict(paths=paths,length_matrix=matrix)
        step=lsqr(J,-r,atol=config['lsqr']['atol'],btol=config['lsqr']['btol'],
                  iter_lim=config['lsqr']['iterations'],damp=config['lsqr']['damping'])[0]
        bound=settings['a_bound'];accepted=False
        for backtrack in range(settings['line_search_steps']):
            proposal=np.clip(a+(.5**backtrack)*step,-bound,bound)
            f,_,_=evaluate(proposal,False)
            if f<metrics['total']:
                a=proposal;accepted=True;break
        if not accepted:return 'No decreasing bounded LSQR step'
        record(a,iteration)
        if last is not None and abs(last-f)<=settings['relative_loss_tolerance']*max(1.,abs(last)):
            return 'Relative loss tolerance reached'
        last=f
    return 'Maximum nonlinear iterations reached'
