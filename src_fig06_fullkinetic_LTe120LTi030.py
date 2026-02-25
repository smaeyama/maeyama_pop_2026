#!/usr/bin/env python
# coding: utf-8

# ## Slab ETG mode with fullkinetic ion
# 
# This script:
# - Imports dispersion solver utilities.
# - Defines equilibrium and kinetic parameters for gyrokinetic electrons and fullkinetic ions.
# - Maps the complex-frequency plane by plotting $1/|D(\omega)|$ to search for roots of the dispersion relation.
# - Tracks roots found by sweeping the perpendicular wavenumber and follows each dispersion branch.
# - Assembles and plots the resulting branches to display both real frequencies and growth/damping rates.

# ### (i) Parameter Setup

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from eigen_value_problem import findroot, findroot_nearby, dispersion_relation

ky = 10                        # Poloidal wavenumber. ky*rho_ref
kl = 6.0                       # Parallel wavenumber. kl*R
debye2 = 0.5**2 / 3670           # Debye length squared.
ms = [1.0/3670.0,1.0]            # Mass. [Electron, Ion]
es = [-1.0,1.0]                  # Electric Charge. [Electron, Ion]
ns = [1.0,1.0]                   # Density. [Electron, Ion] 
Ts = [1.0,1.0]                   # Temperature. [Electron, Ion]
R_Ln = [30.0,30.0]                 # Density gradient scale length. [Electron, Ion]
R_Lt = [120.0,30.0]                 # Temperature gradient scale length. [Electron, Ion]
# rho_star = 0.01 / np.sqrt(ms[1]) # Ratio of gyroradius to scale length. NOTE: rho_ref is electron
rho_star = 0.0015 # Ratio of gyroradius to scale length. NOTE: rho_ref is ion
flag_electron = "gyrokinetic"
flag_ion = "fullkinetic"
param = [ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion]

import pickle
with open('./data/fig06_param.pkl', 'wb') as f:
    pickle.dump(param, f)


# ### (ii) Find roots in complex w plane.

# In[2]:


### Draw 1/|D(w)| in complex w plane. D(w)=0 is a solution. ###
# wr_l, wr_r, wi_d, wi_u = [550,800, -100,300]
# wr_l, wr_r, wi_d, wi_u = [400,1200, -10,200]
wr_l, wr_r, wi_d, wi_u = [-50,1400, -50,100]
nwr=1000
nwi=1000
wr = np.linspace(wr_l,wr_r,nwr)
wi = np.linspace(wi_u,wi_d,nwi)
wc = wr.reshape(1,nwr) + 1j*wi.reshape(nwi,1)
zz = 1/np.abs(dispersion_relation(wc,param))
zz = np.nan_to_num(zz)
plt.pcolormesh(wr,wi,zz,vmin=0,vmax=zz.max()/50,cmap="afmhot_r")
plt.title(r"$1/|D(\omega)|$")
plt.xlabel(r"$Re[\omega]$")
plt.ylabel(r"$Im[\omega]$")
plt.colorbar()
# plt.contour(wr,wi,zz,levels=20)
# plt.show()

### Find a root of D(w)=0 ###
Omega_ci = es[1]/ms[1]/rho_star
w0_list = [-3.3-4.4j,  # ITG
            389-43j,   # ETG
            692+14j,   # IBW(+1)
            1382+0.7j, # IBW(+2)
           ]
for i, w0 in enumerate(w0_list):
    eigenroot, ier = findroot_nearby(func=dispersion_relation,xinit=w0,param=param)
    if ier == 0:
        print("A root =",eigenroot)
        w0_list[i] = eigenroot
    if ier == 1:
        print("Cannot find a root. ierr=",ier)
    plt.scatter(eigenroot.real,eigenroot.imag,marker="+",c="cyan")
plt.tight_layout()
plt.show()

print(param)
print(w0_list)
print("Electron cyclotron frequency: Omega_ce [v_te/R]",es[0]/ms[0]/rho_star)
print("Ion cyclotron frequency: Omega_ci [v_te/R]",es[1]/ms[1]/rho_star, Omega_ci)
print("rho_star_e = rho_te / R =",rho_star * np.sqrt(ms[0]*Ts[0])/np.abs(es[0]))
print("rho_star_i = rho_ti / R =",rho_star * np.sqrt(ms[1]*Ts[1])/np.abs(es[1]))
print("rho_ti/rho_te =", np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0])))

print(eigenroot / (kl * np.sqrt(2*Ts[0]/ms[0])))


# ### (iii) ky scan

# In[3]:


# Calculate eigenmodes vs ky, scan down and up for each branch

disp_all = []

# Define ky scans
ky_up = np.linspace(ky, 500, 500)
ky_dn = np.linspace(ky, 0.2, 1000)
# ky_up = np.linspace(5, 10, 10)
# ky_dn = np.linspace(5, 0.01, 500)

# 1st mode
for w0_ref in w0_list:
    w0 = w0_ref
    for wky in ky_dn:  # scan down
        # wkl = theta * wky
        wkl = kl
        wparam = [wky, wkl, debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt, flag_electron, flag_ion]
        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)
        if ier == 1:  # root finding failed
            eigenroot, ier = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier == 1:
                print(ier, wky, w0)
        disp_all.append([wky, eigenroot.real, eigenroot.imag])
        w0 = eigenroot
    w0 = w0_ref
    for wky in ky_up:  # scan up
        # wkl = theta * wky
        wkl = kl
        wparam = [wky, wkl, debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt, flag_electron, flag_ion]
        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)
        if ier == 1:
            eigenroot, ier = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier == 1:
                print(ier, wky, w0)
        disp_all.append([wky, eigenroot.real, eigenroot.imag])
        w0 = eigenroot


# Plot results
disp_all = np.array(disp_all)
plt.plot(disp_all[:, 0], disp_all[:, 1], "o", label="Real frequency")  # ω_r
plt.legend()
plt.show()
plt.plot(disp_all[:, 0], disp_all[:, 2], "o", label="Linear growth rate")  # γ
plt.legend()
plt.tight_layout()
plt.show()


# In[4]:


### Analytic approximation with ne_r=0 ###
from scipy.special import ive
Omega_ci = es[1]/ms[1]/rho_star
kperp = np.linspace(1,200,1000)
bik = kperp**2*ms[1]*Ts[1]/es[1]**2
G0i = ive(0,bik)
G1i = ive(1,bik)
ne_r = 0.0
omega_r0 = (1 - G0i) * Omega_ci / (1 - G0i - G1i) # Real frequency

dne_r_domega = 0.0
bek = kperp**2*ms[0]*Ts[0]/es[0]**2
G0e = ive(0,bek)
G1e = ive(0,bek)
alpha_0e = omega_r0 / (kl * np.sqrt(2*Ts[0]/ms[0]))
alpha_ne = (- kperp*Ts[0]*R_Ln[0]/es[0]) / (kl * np.sqrt(2*Ts[0]/ms[0]))
alpha_Te = (- kperp*Ts[0]*R_Lt[0]/es[0]) / (kl * np.sqrt(2*Ts[0]/ms[0]))
ne_i = np.sqrt(np.pi)*np.exp(-alpha_0e**2)*G0e*(-alpha_0e + alpha_ne + alpha_Te*(alpha_0e**2 - bek*(1-G1e/G0e) - 0.5))
omega_i1 = ne_i / (Omega_ci*G1i/(omega_r0-Omega_ci)**2) # Linear growthrate
###


# Plot real frequencies of Ion Bernstein wave for each mode (k_parallel = 0)
# Combine data for each mode: "down" (ky_dn) and "up" (ky_up) branches

len_dn = len(ky_dn)
len_up = len(ky_up)
ndisp = int(disp_all.shape[0] / (len_dn + len_up))  # Number of modes

fig = plt.figure(figsize=(4,3),dpi=150)
ax = fig.add_subplot(111)
for i in range(ndisp):
    disp_dn = disp_all[(len_dn+len_up)*i:(len_dn+len_up)*i+len_dn,:]
    disp_up = disp_all[(len_dn+len_up)*i+len_dn:(len_dn+len_up)*(i+1),:]
    disp_i = np.concatenate([disp_dn[::-1,:],disp_up],axis=0)
    ax.plot(disp_i[:,0],disp_i[:,1])
# ### Analytic approximation ###
ax.plot(kperp,omega_r0,"--")
###
ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Real frequency $\omega_r [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
ax.set_ylim(-100,2100)
# ax.set_ylim(-20,3)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")
ax2.set_xscale("log")
ax.grid(lw=0.5)
plt.show()

fig = plt.figure(figsize=(4,3),dpi=150)
ax = fig.add_subplot(111)
for i in range(ndisp):
    disp_dn = disp_all[(len_dn+len_up)*i:(len_dn+len_up)*i+len_dn,:]
    disp_up = disp_all[(len_dn+len_up)*i+len_dn:(len_dn+len_up)*(i+1),:]
    disp_i = np.concatenate([disp_dn[::-1,:],disp_up],axis=0)
    ax.plot(disp_i[:,0],disp_i[:,2])
### Analytic approximation ###
plt.plot(kperp,omega_i1,"--")
###

ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Linear growthrate $\gamma [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
vmax = disp_all[:,2].max()
# ax.set_ylim(-vmax,vmax)
ax.set_yscale("log")
ax.set_ylim(1e-3*vmax,vmax)
ax.set_ylim(0.3,300)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")
ax2.set_xscale("log")
ax.grid(lw=0.5)
plt.show()


# In[5]:


len_dn = len(ky_dn)
len_up = len(ky_up)
ndisp = int(disp_all.shape[0] / (len_dn + len_up))  # Number of modes

disp_list = []
for i in range(ndisp):
    disp_dn = disp_all[(len_dn+len_up)*i:(len_dn+len_up)*i+len_dn,:]
    disp_up = disp_all[(len_dn+len_up)*i+len_dn:(len_dn+len_up)*(i+1),:]
    disp_i = np.concatenate([disp_dn[::-1,:],disp_up],axis=0)
    disp_list.append(disp_i)
print(len(disp_list))
print([d.shape for d in disp_list])


import pandas as pd
colnames = ["ky", "omega_r", "gamma"]
df_list = [pd.DataFrame(arr, columns=colnames) for arr in disp_list]
print(len(df_list))
print([df.shape for df in df_list])
for df in df_list:
    print(df)

import pickle
with open('./data/fig06_ky_scan.pkl', 'wb') as f:
    pickle.dump(df_list, f)


# In[6]:


import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

class DispersionScanner:
    def __init__(self, w0_ref, param_init):
        self.df = pd.DataFrame(columns=["ky", "kl", "omega_r", "gamma"])
        self.tree = None
        self.w0_ref = w0_ref
        self.param_init = param_init

    def _update_tree(self):
        if len(self.df) > 0:
            points = np.column_stack([self.df["ky"].values, self.df["kl"].values])
            self.tree = cKDTree(points)
        else:
            self.tree = None

    def get_initial_guess(self, ky_new, kl_new, k=3):
        if self.tree is None:
            # データがまだない場合
            return self.w0_ref
        else:
            dists, idxs = self.tree.query([ky_new, kl_new], k=min(k, len(self.df)))
            if np.isscalar(idxs):
                guess = self.df.iloc[idxs]
                return guess["omega_r"] + 1j * guess["gamma"]
            else:
                guess = self.df.iloc[idxs]
                return np.mean(guess["omega_r"] + 1j * guess["gamma"])

    def add_point(self, ky, kl, omega_r, gamma):
        self.df.loc[len(self.df)] = [ky, kl, omega_r, gamma]
        self._update_tree()

    def scan_point(self, ky, kl, dispersion_relation, params_base):
        # 初期値を取得
        w0 = self.get_initial_guess(ky, kl)
        # root finder
        wparam = [ky, kl] + params_base
        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)
        if ier == 0:
            self.add_point(ky, kl, eigenroot.real, eigenroot.imag)
            return eigenroot
        else:
            eigenroot, ier = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier == 1:
                print(f"Failed at ky={ky}, kl={kl}")
                return None

scanner_list = []
for w0 in w0_list:
    params_base = [debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt, flag_electron, flag_ion]
    param_init = [ky, kl] + params_base

    scanner = DispersionScanner(w0_ref=w0, param_init=param_init)

    # スキャン点のリスト
    ky_up = np.linspace(ky, 100, 100)
    ky_dn = np.linspace(ky, 0.1, 300)
    ky_scan = np.concatenate([ky_up, ky_dn])
    kl_up = np.linspace(kl,14.0,60)
    kl_dn = np.linspace(kl,0.02,60)
    kl_scan = np.concatenate([kl_up, kl_dn])
    ky2,kl2 = np.meshgrid(ky_scan,kl_scan)
    kykl = np.stack([ky2,kl2],axis=-1)
    print(ky_scan.shape,kl_scan.shape,ky2.shape,kl2.shape,kykl.shape)
    points_to_scan = kykl.reshape(-1,2)
    print(points_to_scan.shape)

    for wky, wkl in points_to_scan:
        scanner.scan_point(wky, wkl, dispersion_relation, params_base)

    print(scanner.df)
    scanner_list.append(scanner)


# In[7]:


import pickle

with open('./data/fig06_kykl_scan.pkl', 'wb') as f:
    pickle.dump(scanner_list, f)


# In[8]:


import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import numpy as np

scanner = scanner_list[0]

# 元データ
ky_vals = scanner.df["ky"].values
kl_vals = scanner.df["kl"].values
gamma_vals = scanner.df["gamma"].values

# プロット範囲
ky_min, ky_max = ky_vals.min(), ky_vals.max()
kl_min, kl_max = kl_vals.min(), kl_vals.max()

# 補間用の格子
ky_grid = np.linspace(ky_min, ky_max, 400)
kl_grid = np.linspace(kl_min, kl_max, 200)
KY, KL = np.meshgrid(ky_grid, kl_grid)

# 散布データ → 格子データへ補間
GAMMA_grid = griddata(
    points=np.column_stack([ky_vals, kl_vals]),
    values=gamma_vals,
    xi=(KY, KL),
    method='linear'  # 'cubic' も可
)

# プロット
print(param)
plt.figure(figsize=(6,4), dpi=150)
pcm = plt.pcolormesh(KY, KL, GAMMA_grid, vmin=0, shading='auto', cmap='plasma')
# plt.xlim(0,5)
plt.colorbar(pcm, label=r"$\gamma$")
plt.xlabel(r"$k_y$")
plt.ylabel(r"$k_\parallel$")
plt.title(r"ITG growth rate $\gamma$ vs $k_y$ & $k_\parallel$")
# plt.xscale("log")
# plt.xlim(1e-1,100)
# plt.yscale("log")
# plt.ylim(1e-2,4)
plt.tight_layout()
plt.show()


# In[9]:


import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import numpy as np

scanner = scanner_list[1]

# 元データ
ky_vals = scanner.df["ky"].values
kl_vals = scanner.df["kl"].values
gamma_vals = scanner.df["gamma"].values


# プロット範囲
ky_min, ky_max = ky_vals.min(), ky_vals.max()
kl_min, kl_max = kl_vals.min(), kl_vals.max()

# 補間用の格子
ky_grid = np.linspace(ky_min, ky_max, 400)
kl_grid = np.linspace(kl_min, kl_max, 200)
KY, KL = np.meshgrid(ky_grid, kl_grid)

# 散布データ → 格子データへ補間
GAMMA_grid = griddata(
    points=np.column_stack([ky_vals, kl_vals]),
    values=gamma_vals,
    xi=(KY, KL),
    method='linear'  # 'cubic' も可
)

# プロット
print(param)
plt.figure(figsize=(6,4), dpi=150)
pcm = plt.pcolormesh(KY, KL, GAMMA_grid, vmin=0, shading='auto', cmap='plasma')
# plt.xlim(0,5)
plt.colorbar(pcm, label=r"$\gamma$")
plt.xlabel(r"$k_y$")
plt.ylabel(r"$k_\parallel$")
plt.title(r"ETG growth rate $\gamma$ vs $k_y$ & $k_\parallel$")
# plt.xscale("log")
# plt.xlim(1e-1,100)
# plt.yscale("log")
# plt.ylim(1e-2,4)
plt.tight_layout()
plt.show()


# In[10]:


import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import numpy as np

scanner = scanner_list[1]

# 元データ
ky_vals = scanner.df["ky"].values
kl_vals = scanner.df["kl"].values
gamma_vals = scanner.df["gamma"].values


# プロット範囲
ky_min, ky_max = ky_vals.min(), ky_vals.max()
kl_min, kl_max = kl_vals.min(), kl_vals.max()

# 補間用の格子
ky_grid = np.linspace(ky_min, ky_max, 400)
kl_grid = np.linspace(kl_min, kl_max, 200)
KY, KL = np.meshgrid(ky_grid, kl_grid)

# 散布データ → 格子データへ補間
GAMMA_grid = griddata(
    points=np.column_stack([ky_vals, kl_vals]),
    values=gamma_vals,
    xi=(KY, KL),
    method='linear'  # 'cubic' も可
)

# プロット
print(param)
plt.figure(figsize=(6,4), dpi=150)
pcm = plt.pcolormesh(KY, KL, GAMMA_grid, vmin=0, shading='auto', cmap='plasma')
# plt.xlim(0,5)
plt.colorbar(pcm, label=r"$\gamma$")
plt.xlabel(r"$k_y$")
plt.ylabel(r"$k_\parallel$")
plt.title(r"ETG growth rate $\gamma$ vs $k_y$ & $k_\parallel$")
plt.xlim(22,25)
plt.ylim(7,10)
plt.tight_layout()
plt.show()


# In[ ]:




