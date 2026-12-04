"""SciPy L-BFGS-B, with exact matched discrete-adjoint derivatives."""
import numpy as np
from scipy.optimize import minimize

def run(objective,a,config,evaluate,record):
    settings=config['optimizer'];iteration=[0]
    def fun(x):
        f,g,_=evaluate(x);return f,g
    def callback(x):
        iteration[0]+=1;record(x,iteration[0])
    result=minimize(fun,a.ravel().copy(),jac=True,method='L-BFGS-B',callback=callback,
                    bounds=[(-settings['a_bound'],settings['a_bound'])]*a.size,
                    options=dict(maxiter=settings['max_iterations'],gtol=settings['gradient_tolerance'],
                                 ftol=settings['relative_loss_tolerance'],maxls=settings['line_search_steps']))
    return result.message
