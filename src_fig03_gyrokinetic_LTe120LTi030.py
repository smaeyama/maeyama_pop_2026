#!/usr/bin/env python
# coding: utf-8

# ## Slab ETG mode with gyrokinetic ion
# 
# This script:
# - Imports dispersion solver utilities.
# - Defines equilibrium and kinetic parameters for gyrokinetic electrons and kinetic ions (at k_parallel = 0).
# - Maps the complex-frequency plane by plotting $1/|D(\omega)|$ to search for roots of the dispersion relation.
# - Tracks roots found by sweeping the perpendicular wavenumber and follows each dispersion branch.
# - Assembles and plots the resulting branches to display both real frequencies and growth/damping rates.
# 

# ### (i) Parameter Setup

# In[1]:


alpha = 1.0
print("R/Ln=",2*(1-alpha)+30*alpha)
print("R/LTi=",8.0*(1-alpha)+30*alpha)
print("R/LTe=",8.0*(1-alpha)+120*alpha)
print("kl=",0.5*(1-alpha)+6.0*alpha)


# In[2]:


import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt
from eigen_value_problem import findroot, findroot_nearby, dispersion_relation

ky = 20                         # Poloidal wavenumber. ky*rho_ref
# theta = 0.5                    # Tilt angle. theta = ky*rho_ref / (kl*R)
# kl = 1.9                       # Parallel wavenumber. kl*R
kl = 6.0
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
flag_ion = "gyrokinetic"
param = [ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion]
print(kl*rho_star, 1/240)
print(ky,ky*np.sqrt(ms[1]))
print(R_Lt,np.array(R_Lt)*0.01)

import pickle
with open('./data/fig03_param.pkl', 'wb') as f:
    pickle.dump(param, f)


# ### (ii) Find roots in complex w plane.

# In[3]:


### Draw 1/|D(w)| in complex w plane. D(w)=0 is a solution. ###
wr_r = 400
wr_l = -20
wi_u = 130
wi_d = -10
# wr_r = 10
# wr_l = -10
# wi_u = 10
# wi_d = -10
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
w0_list = [-1.4-5.3j,     # ITG
           387+122j,      # ETG
           #  Omega_ci,   # IBW(+1)
           # -Omega_ci,   # IBW(-1)
           #  2*Omega_ci, # IBW(+2)
           # -2*Omega_ci, # IBW(-2)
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


# ### (iii) ky scan

# In[4]:


# Calculate eigenmodes vs ky, scan down and up for each branch

disp_all = []

# Define ky scans
ky_up = np.linspace(ky, 500, 1000)
ky_dn = np.linspace(ky, 0.2, 200)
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


# In[5]:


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
    print(disp_i.shape)
# ax.set_title(r"Electron temperature gradient mode")
ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Real frequency $\omega_r [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
ax.set_ylim(-100,2100)
# ax.set_ylim(-5,3)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()    # 上側に新しい x 軸を作成
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")  # 軸ラベル（例えば電子スケール）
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
# ax.set_title(r"Electron temperature gradient mode")
ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Linear growthrate $\gamma [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
vmax = disp_all[:,2].max()
ax.set_ylim(-vmax,vmax)
ax.set_yscale("log")
ax.set_ylim(1e-3*vmax,vmax)
ax.set_ylim(0.3,300)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()    # 上側に新しい x 軸を作成
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")  # 軸ラベル（例えば電子スケール）
ax2.set_xscale("log")
ax.grid(lw=0.5)
plt.show()


# In[6]:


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
with open('./data/fig03_ky_scan.pkl', 'wb') as f:
    pickle.dump(df_list, f)


# In[7]:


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
    kl_up = np.linspace(kl,14.0,40)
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


# In[8]:


import pickle

with open('./data/fig03_kykl_scan.pkl', 'wb') as f:
    pickle.dump(scanner_list, f)


# In[9]:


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
# plt.xscale("log")
# plt.xlim(1e-1,100)
# plt.yscale("log")
# plt.ylim(1e-2,4)
plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:




