"""Identical residual stack and objective for LSQR and L-BFGS-B."""
from __future__ import annotations
import numpy as np
from scipy.sparse.linalg import LinearOperator
from ..model.slowness import fields
from ..forward.traveltimes import predicted_arrivals
from ..gradients.discrete_adjoint import tangent
from ..gradients.ray_sensitivity import ray_matrix
from .data_loss import residual
from .regularization import spatial_operator

class Objective:
    """Current event + mean previously selected training events + common priors."""
    def __init__(self,forward,contexts,config):
        self.forward=forward;self.grid=forward.grid;self.contexts=contexts;self.config=config
        self.D=spatial_operator(self.grid);self.last=None

    def linearize(self,a,sensitivity='discrete'):
        """Return residuals and a matrix-free Jacobian wrt the independent a field."""
        a=np.asarray(a,dtype=float).reshape(self.grid.shape);s,ds=fields(a,self.grid)
        blocks=[];pieces=[];data=[];sensitivity_diag=np.zeros(a.size)
        for event,hypothesis,coefficient in self.contexts:
            prediction,tape=predicted_arrivals(self.forward,s,event,hypothesis)
            raw,root=residual(event,prediction);root=root*np.sqrt(coefficient)
            matrix=None;paths=None
            if sensitivity=='ray':matrix,paths=ray_matrix(self.forward,tape,event,hypothesis,self.config['rays'])
            blocks.append((event,hypothesis,root,matrix));pieces.append(root*raw)
            data.append(float(np.sum(event.weights*raw**2)/event.weights.sum()))
        ls=self.config['loss']['lambda_spatial'];lp=self.config['loss']['lambda_prior']
        spatial=self.D@a.ravel();prior=(s/self.grid.reference-1).ravel()/np.sqrt(a.size)
        pieces.extend([np.sqrt(ls)*spatial,np.sqrt(lp)*prior]);vector=np.concatenate(pieces)
        prior_d=np.sqrt(lp)*ds.ravel()/self.grid.reference.ravel()/np.sqrt(a.size)
        def matvec(v):
            v=np.asarray(v).ravel();delta_s=(ds.ravel()*v).reshape(a.shape);result=[]
            for e,h,root,matrix in blocks:
                tape=self.forward.field(s,h.xyz) if matrix is None else None
                values=tangent(self.forward,tape,h.xyz,e.receivers,delta_s) if matrix is None else matrix@delta_s.ravel()
                result.append(root*values)
            return np.concatenate(result+[np.sqrt(ls)*(self.D@v),prior_d*v])
        def rmatvec(v):
            v=np.asarray(v).ravel();result=np.zeros(a.shape);start=0
            for e,h,root,matrix in blocks:
                tape=self.forward.field(s,h.xyz) if matrix is None else None
                size=len(e.stations);coeff=root*v[start:start+size];start+=size
                result+=((self.forward.backward(tape,h.xyz,e.receivers,coeff) if matrix is None
                          else np.asarray(matrix.T@coeff).reshape(a.shape))*ds)
            value=result.ravel()+np.sqrt(ls)*(self.D.T@v[start:start+self.D.shape[0]])
            return value+prior_d*v[start+self.D.shape[0]:]
        operator=LinearOperator((len(vector),a.size),matvec=matvec,rmatvec=rmatvec,dtype=float)
        self.last=dict(data=data[0],replay_mean=float(np.mean(data[1:])) if len(data)>1 else 0.,
                       spatial=float(spatial@spatial),prior=float(prior@prior),total=float(vector@vector),
                       observations=sum(len(e.stations) for e,_,_ in self.contexts),
                       spatial_weighted=float(ls*(spatial@spatial)),prior_weighted=float(lp*(prior@prior)))
        return vector,operator,self.last.copy()

    def evaluate(self,a,gradient=True):
        vector,J,metrics=self.linearize(a)
        return metrics['total'],2*J.rmatvec(vector) if gradient else None,metrics
