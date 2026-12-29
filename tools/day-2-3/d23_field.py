"""One fixed mass field shared by mask and support. Units: metres; X width, Y posterior, Z up.
Use only against frozen calibration. No license to claim real anatomy.
"""
MID_X=.00021548
# Bounds registered before any fitting: 4 mm per component, 5 mm vector norm; geometrically small perturbations.
MAX_AXIS=.004
MAX_NORM=.005

def smooth(a,b,x):
    t=min(1.,max(0.,(x-a)/(b-a)))
    return t*t*(3.-2.*t)

def weights(v):
    x,y,z=map(float,v)
    dx=x-MID_X
    # Keep orbital/upper malar plane z>=20 mm fixed; leave temple/cap and all posterior and shoulder support fixed.
    # No movement near the nose or perioral area; affects paired lateral planes without equalizing them.
    w=smooth(.04,.068,abs(dx))*smooth(-.073,-.044,z)*(1.-smooth(-.015,.020,z))*(1.-smooth(.027,.075,y))
    return (1. if dx>=0 else -1.)*min(abs(dx)/.077,1.)*w,w

def delta(v, width=0.,depth=0.):
    w,d=weights(v)
    return (float(width)*w,float(depth)*d,0.)

def moved(v,width=0.,depth=0.):
    return tuple(x+y for x,y in zip(v,delta(v,width,depth)))

def validate(width,depth):
    assert max(abs(width),abs(depth))<=MAX_AXIS+1e-10
    assert width*width+depth*depth<=MAX_NORM*MAX_NORM+1e-10
