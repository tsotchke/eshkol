"""Synthetic reference fixture, not either social-post implementation or Eshkol execution."""
import json, math
from fractions import Fraction as F
import numpy as np

def recurrent(q,k,v,g,s=None):
    s=np.zeros((k.shape[1],v.shape[1]),dtype=q.dtype) if s is None else s.copy()
    y=[]
    for a,b,c in zip(q,k,v):
        s=g*s+np.outer(b,c); y.append(a@s)
    return np.array(y),s

def dense(q,k,v,g):
    n=len(q); i=np.arange(n)[:,None]; j=np.arange(n)[None,:]
    m=np.where(i>=j,g**np.maximum(i-j,0),0)
    return ((q@k.T)*m)@v

def chunked(q,k,v,g,c):
    state=None; y=[]
    for i in range(0,len(q),c):
        z,state=recurrent(q[i:i+c],k[i:i+c],v[i:i+c],g,state);y.append(z)
    return np.concatenate(y),state

def weighted_objective(q,k,v,g,w): return float(np.sum(recurrent(q,k,v,g)[0]*w))
def analytic(q,k,v,g,w):
    n=len(q); s=[]; prev=np.zeros((k.shape[1],v.shape[1]));
    for b,c in zip(k,v):
        prev=g*prev+np.outer(b,c);s.append(prev)
    gm=0.; dq=np.zeros_like(q);dk=np.zeros_like(k);dv=np.zeros_like(v);ds=np.zeros_like(prev)
    for t in range(n-1,-1,-1):
        dq[t]=s[t]@w[t]; ds+=np.outer(q[t],w[t]);
        dk[t]=ds@v[t]; dv[t]=ds.T@k[t];
        if t:gm+=float(np.sum(ds*s[t-1]))
        ds=g*ds
    return dq,dk,dv,gm

def memory(q,k,v):
    z=q@k.T; z-=z.max(axis=-1,keepdims=True); z=np.exp(z);a=z/z.sum(axis=-1,keepdims=True);return a@v,a

def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
maximum=0.; checks=0; chunks=0; causal=0; gradient_max=0.; gradient_checks=0; unitchecks=0; attentionchecks=0; mutants=0
for seed in (17,23,42):
  r=np.random.default_rng(seed)
  for n in (1,7,31,128):
    q,k=r.normal(size=(2,n,4));v=r.normal(size=(n,3));w=r.normal(size=(n,3))
    for g in (.125,.75,.99):
      yy,ss=recurrent(q,k,v,g);zz=dense(q,k,v,g);err=float(np.max(np.abs(yy-zz)));maximum=max(maximum,err);assert np.allclose(yy,zz,atol=1e-11,rtol=1e-11);checks+=1
      for c in (1,4,8,16,64):
        yc,sc=chunked(q,k,v,g,c);assert np.allclose(yc,yy,atol=1e-11,rtol=1e-11) and np.allclose(sc,ss,atol=1e-11,rtol=1e-11);chunks+=1
      if n>1:
        k2=k.copy();k2[-1]+=123.;assert np.allclose(recurrent(q,k2,v,g)[0][:-1],yy[:-1]);causal+=1
      if n==7:
        dq,dk,dv,dg=analytic(q,k,v,g,w);dirs=[r.normal(size=x.shape) for x in (q,k,v)];eg=0.05
        pred=sum(float(np.sum(x*y)) for x,y in zip((dq,dk,dv),dirs))+dg*eg
        h=1e-6;fd=(weighted_objective(q+h*dirs[0],k+h*dirs[1],v+h*dirs[2],g+h*eg,w)-weighted_objective(q-h*dirs[0],k-h*dirs[1],v-h*dirs[2],g-h*eg,w))/(2*h)
        gradient_checks+=1;gradient_max=max(gradient_max,abs(pred-fd));assert np.isclose(pred,fd,atol=2e-6,rtol=2e-7)
      kk=r.normal(size=(8,4)); vv=r.normal(size=(8,3));m,a=memory(q,kk,vv); assert np.allclose(a.sum(-1),1) and np.all(np.isfinite(m));attentionchecks+=1
      x=r.normal(size=(n,4));nrm=unit(x);assert np.allclose(np.linalg.norm(nrm,axis=-1),1);unitchecks+=1
# Exact scalar recurrence with q,k,v, gamma; compare direct sum, then derivative in gamma.
q=[F(2),F(-1),F(3)];k=[F(1,2),F(-2),F(4,3)];v=[F(3),F(1,5),F(-1)];g=F(2,3);s=F(0);d=F(0); exact=[]
for t in range(3):
  d=s+g*d;s=g*s+k[t]*v[t];a=q[t]*s; da=q[t]*d
  b=q[t]*sum(g**(t-j)*k[j]*v[j] for j in range(t+1));db=q[t]*sum((t-j)*g**(t-j-1)*k[j]*v[j] for j in range(t))
  assert (a,da)==(b,db);exact.append([str(a),str(da)])
# Negative: wrong exponent and chunk reset must be detected in a 3-token fixture.
q0=np.ones((3,1));k0=np.ones((3,1));v0=np.ones((3,1));y0,_=recurrent(q0,k0,v0,.5)
for bad in (dense(q0,k0,v0,.5)*.5, np.ones_like(y0), dense(q0,k0,v0,1.0)):
  assert not np.allclose(y0,bad);mutants+=1
print(json.dumps({'scope':'synthetic retention core, generic slot softmax and sphere normalization; no user model or engine benchmark','dense_recurrent_checks':checks,'chunk_state_checks':chunks,'causality_checks':causal,'gradient_direction_checks':gradient_checks,'gradient_max_abs_difference_finite_difference':gradient_max,'max_abs_dense_recurrent':maximum,'memory_softmax_checks':attentionchecks,'unit_norm_checks':unitchecks,'exact_fraction_output_and_gamma_derivative':exact,'negative_controls':mutants},indent=2))
