import numpy as np
from itertools import product
def smooth(x):
    r=np.clip(x,0.,1.); return r*r*r*(10+r*(-15+6*r))
def win(x,a,b,l,h): return smooth((x-a)/l)*smooth((b-x)/h)
def integ(r): return r**6-3*r**5+2.5*r**4
def extra(x,a,w):
    t=(abs(x)-a)/w; r=np.clip(t,0.,1.); return np.sign(x)*w*(integ(r)+np.maximum(t-1.,0.))
def softcap(t,cap,d):
    r=np.clip((t-(cap-d))/(2*d),0.,1.); return np.where(t<=cap-d,t,np.where(t>=cap+d,cap,cap-d+2*d*(r-integ(r))))
def common(p,c):
    x=p[:,0]-c['xcenter'];y=p[:,1];z=p[:,2]
    y0,yw,z0,zw=c['posterior'];post=smooth((y-y0)/yw);under=smooth((z0-z)/zw)
    return x,y,z,1-post*(1-under)
def raw_map(p,c):
    x,y,z,mask=common(p,c);A,ma,bu,te=c['amp'];rx=extra(x,*c['radial'])
    dx=-A*rx*win(z,*c['width_z'])*mask*win(y,*c['width_y'])
    denom,cap,capfade=c['lat'];lat=softcap(abs(rx)/denom,cap,capfade);front=win(y,*c['depth_y'])
    mz,ms,mhi,mfade=c['malar'];bz,bs,bhi,bfade,blo,blfade=c['buccal'];tz,ts,tlo,tlf,thi,thf=c['temple']
    mal=-ma*np.exp(-.5*((z-mz)/ms)**2)*smooth((mhi-z)/mfade)
    buc=bu*np.exp(-.5*((z-bz)/bs)**2)*smooth((bhi-z)/bfade)*smooth((z-blo)/blfade)
    tem=te*np.exp(-.5*((z-tz)/ts)**2)*smooth((z-tlo)/tlf)*smooth((thi-z)/thf)
    return np.c_[dx,(mal+buc+tem)*lat*front*mask,np.zeros(len(p))]
def basis(p,c):
    x,y,z,mask=common(p,c);a,w=c['corr_lat'];lat=smooth((abs(x)-a)/w);lh,lf,ll,lg=c['corr_low'];ul,uf,uh,ug=c['corr_up'];low=smooth((lh-z)/lf)*smooth((z-ll)/lg);up=smooth((z-ul)/uf)*smooth((uh-z)/ug);G=np.c_[abs(x),y,z];D=[]
    centers=list(product(*c['corr_grid_low']))+list(product(*c['corr_grid_up']))
    for C in centers:
        g=np.exp(-.5*np.sum(((G-np.asarray(C))/np.asarray(c['corr_sigma']))**2,axis=1));w0=g*lat*mask*win(y,*c['corr_y'])*(up if C[2]>c['corr_split'] else low)
        for k in (0,1):
            v=np.zeros_like(p);v[:,k]=w0*(np.sign(x) if k==0 else 1.);D.append(v)
    B=np.asarray(D).transpose(1,2,0);B[abs(B)<1e-14]=0.;return B
def displacement(P,c):
    p=np.asarray(P,dtype=float)*1000.;D=raw_map(p,c)+np.einsum('ijk,k->ij',basis(p,c),np.asarray(c['coeff'],float));D[abs(D)<1e-9]=0.;return D/1000.
