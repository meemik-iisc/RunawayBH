import numpy as np
import matplotlib.pyplot as plt


theta = np.linspace(1e-3,np.pi-1e-3,1000) 
r = np.sqrt(3*(1-(theta/np.tan(theta))))/np.sin(theta)
R = r*np.sin(theta)
z = r*np.cos(theta)
# exact (analytic) derivative dR/dz = (dR/dθ)/(dz/dθ)
df = -1/np.tan(theta) + theta/np.sin(theta)**2     # d/dθ (1 - θ cotθ)
dR = 3*df/(2*R)                                    # dR/dθ
dz = dR/np.tan(theta) - R/np.sin(theta)**2         # dz/dθ
dRdz = dR/dz
# asymptote as z -> -inf: R^3 = 3π|z|,  dR/dz = -π/R^2
R_asym = (3*np.pi*np.abs(z))**(1/3)
dRdz_asym = -np.pi/R_asym**2

plt.plot(z,R)
plt.plot(z,R_asym,'--',label=r'$R=(3\pi|z|)^{1/3}$')
plt.legend()
plt.xlim([-2000,1])
plt.ylim([0,50])

# dR/dz on the downstream wing (z<0), plotted as |dR/dz| vs |z|
m = z < 0
plt.figure()
plt.loglog(-z[m], -dRdz[m], label='exact')
plt.loglog(-z[m], -dRdz_asym[m], '--', label=r'$\pi/R^2=(\pi/9)^{1/3}|z|^{-2/3}$')
plt.xlabel(r'$|z|$')
plt.ylabel(r'$|dR/dz|$')
plt.legend()
plt.show()