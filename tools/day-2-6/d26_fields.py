"""Directed crown fields in model mm. Both map identical FaceFit/support points via the same formula.
No overall rescale and no empirical claims about the individual above the sightline.
"""
import numpy as np
def smooth(a,b,z):
 t=np.clip((z-a)/(b-a),0.,1.);return t*t*t*(10.+t*(-15.+6.*t))
def shape(points,which):
 q=np.asarray(points,dtype=float);x,y,z=q.T;v=q.copy()
 protect=smooth(55.,79.,z)
 # Anterior common seam geometry reconstructed from native upper seam polygon.
 # Its sagittal radius is not a measured hairline.
 seam=-44.78+.00730*(x+.65)**2
 if which=='G1':
  a=np.exp(-((y-seam)/16.)**2)
  v[:,1]+=protect*(13.5*np.exp(-((x+.65)/56.)**2)*a)
  v[:,2]+=protect*(12.6*np.exp(-((x+.65)/50.)**2-((y-1)/48.)**2)-7.35*a)
 elif which=='G2':
  # Rear-loaded parietal volume and separately inset upper occipital contour.
  # Reduces the front shelf without increasing global posterior depth.
  a=np.exp(-((y-seam)/17.)**2)
  pull=smooth(27.,69.,y)*np.exp(-((y-77.)/39.)**2)*np.exp(-((x+.65)/74.)**2)
  v[:,1]+=protect*(11.7*np.exp(-((x+.65)/58.)**2)*a-9.2*pull)
  v[:,2]+=protect*(13.2*np.exp(-((x+.65)/53.)**2-((y-23.)/52.)**2)-6.3*a)
 else:
  raise ValueError(which)
 return v
