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

ky = 25.0                        # Poloidal wavenumber. ky*rho_ref
kl = 8.0                         # Parallel wavenumber. kl*R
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
# flag_electron = "fluid_long_wavelength_gyrokinetic"
# flag_electron = "small_alpha_long_wavelength_gyrokinetic"
# flag_ion = "single_cyclotron_resonance_kl0"
param = [ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion]

import pickle
with open('./data/fig07_param.pkl', 'wb') as f:
    pickle.dump(param, f)


# ### (ii) Find roots in complex w plane.

# In[2]:


### Draw 1/|D(w)| in complex w plane. D(w)=0 is a solution. ###
wr_l, wr_r, wi_d, wi_u = [200,1000, -50,160]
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
w0_list = [#-1.4-5.3j,   # ITG
            580+122j,    # ETG
            660+20j,   # IBW(+1)
           #-Omega_ci,   # IBW(-1)
           # 2*Omega_ci, # IBW(+2)
           #-2*Omega_ci, # IBW(-2)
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


# In[3]:


# -----------------------------------------------
# Rectangle scan in (ky, kl):
# (25,8) → (22,8) → (22,9.5) → (25,9.5) → (25,8)
# -----------------------------------------------

disp_all = []

ky_start = 25.0
kl_start = 8.0

ky_min = 22.0
ky_max = 25.0

kl_min = 7.0
kl_max = 9.5

# Sample resolution
N_ky = 1200
N_kl = 1200

# Prepare scan paths
path1_ky = np.linspace(ky_start, ky_min, N_ky)   # ky ↓, kl fixed
path1_kl = np.full_like(path1_ky, kl_start)

path2_ky = np.full(N_kl, ky_min)                 # ky fixed, kl ↑
path2_kl = np.linspace(kl_start, kl_max, N_kl)

path3_ky = np.linspace(ky_min, ky_max, N_ky)     # ky ↑, kl fixed
path3_kl = np.full_like(path3_ky, kl_max)

path4_ky = np.full(N_kl, ky_max)                 # ky fixed, kl ↓
path4_kl = np.linspace(kl_max, kl_start, N_kl)

# Combine into a single path
ky_path = np.concatenate([path1_ky, path2_ky, path3_ky, path4_ky])
kl_path = np.concatenate([path1_kl, path2_kl, path3_kl, path4_kl])

# -----------------------------------------------
# Perform scan
# -----------------------------------------------

for w0_ref in w0_list:

    w0 = w0_ref

    for wky, wkl in zip(ky_path, kl_path):

        wparam = [wky, wkl, debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt,
                  flag_electron, flag_ion]

        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)

        if ier == 1:
            eigenroot, ier = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier == 1:
                print("Root search failed at: ", wky, wkl, " init=", w0)

        disp_all.append([wky, wkl, eigenroot.real, eigenroot.imag])

        # update initial guess
        w0 = eigenroot


# Convert to NumPy
disp_all = np.array(disp_all)
# -----------------------------------------------
# Plot results
# -----------------------------------------------

n_mode=len(w0_list)
n_path=len(ky_path)
disp_mode = disp_all.reshape(n_mode,n_path,4)
print(n_path, disp_all.shape, disp_mode.shape)


plt.scatter(ky_path,kl_path, c=np.arange(len(ky_path)), cmap="viridis", s=10)
plt.show()
plt.plot(ky_path)
plt.plot(kl_path)
plt.show()

plt.figure(figsize=(6,4))
for i in range(n_mode):
    plt.plot(disp_mode[i,:,2])
plt.xlabel("ky")
plt.ylabel("omega_r")
plt.title("Real frequency vs ky")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
for i in range(n_mode):
    plt.plot(disp_mode[i,:,3])
plt.xlabel("ky")
plt.ylabel("gamma")
plt.title("Growth rate vs ky")
plt.grid(True)
plt.show()


# In[4]:


# segment lengths
N1 = len(path1_ky)
N2 = len(path2_ky)
N3 = len(path3_ky)
N4 = len(path4_ky)
# boundaries

b1 = N1
b2 = N1 + N2
b3 = N1 + N2 + N3
boundaries = [b1, b2, b3]

# ----------------------------
# Plot panels
# ----------------------------
fig, (ax_g, ax_w) = plt.subplots(
    2, 1, figsize=(8, 4), sharex=True,
    gridspec_kw={'height_ratios':[1, 1]},
    dpi=150
)

# ---- Growth rate panel ----
for i in range(n_mode):
    ax_g.plot(disp_mode[i,:,3], '-', markersize=2)

for b in boundaries:
    ax_g.axvline(b, linestyle="--", color='k', lw=0.5)

ax_g.set_ylabel(r'Growth rate $\gamma$')
ax_g.grid(True, alpha=0.3)

# ---- Real frequency panel ----
for i in range(n_mode):
    ax_w.plot(disp_mode[i,:,2], '-', markersize=2)

for b in boundaries:
    ax_w.axvline(b, linestyle="--", color='k', lw=0.5)

ax_w.set_ylabel(r'Real frequency $\omega_r$')
ax_w.set_xlabel(r"Scan path")
ax_w.grid(True, alpha=0.3)

# ====================================================
# Add custom top axis with region labels
# ====================================================

def region_labels(x):
    """dummy mapping for tick positions"""
    return x

ax_g.set_xlim(0,N1+N2+N3+N4)
ax_w.set_xticks([0]+boundaries+[N1+N2+N3+N4])
ax_w.set_xticklabels([r"$(k_y,k_\parallel)=(25,8)$",r"$(k_y,k_\parallel)=(22,8)$",r"$(k_y,k_\parallel)=(22,9.5)$",r"$(k_y,k_\parallel)=(25,9.5)$",r"$(k_y,k_\parallel)=(25,8)$"])

fig.tight_layout()
fig.savefig("pdf/fig07a.pdf",dpi=150,bbox_inches="tight")
plt.show()


# In[5]:


import pandas as pd
colnames = ["ky", "kl", "omega_r", "gamma"]
df_list = [pd.DataFrame(arr, columns=colnames) for arr in disp_mode]
print(len(df_list))
print([df.shape for df in df_list])
for df in df_list:
    print(df)

import pickle
with open('./data/fig07_loop_scan.pkl', 'wb') as f:
    pickle.dump(df_list, f)


# In[6]:


# def plot_complex_w_plane(wparam):### Draw 1/|D(w)| in complex w plane. D(w)=0 is a solution. ###
#     wr_l, wr_r, wi_d, wi_u = [450,750, -50,160]
#     nwr=1000
#     nwi=1000
#     wr = np.linspace(wr_l,wr_r,nwr)
#     wi = np.linspace(wi_u,wi_d,nwi)
#     wc = wr.reshape(1,nwr) + 1j*wi.reshape(nwi,1)
#     zz = 1/np.abs(dispersion_relation(wc,wparam))
#     zz = np.nan_to_num(zz)
#     plt.pcolormesh(wr,wi,zz,vmin=0,vmax=zz.max()/50,cmap="afmhot_r")
#     # plt.pcolormesh(wr,wi,np.log(1/zz),vmin=-6,vmax=0,cmap="afmhot_r")
#     plt.title(r"$1/|D(\omega)|$"+f", ky={wparam[0]:5.2f}, kl={wparam[1]:5.2f}")
#     plt.xlabel(r"$Re[\omega]$")
#     plt.ylabel(r"$Im[\omega]$")
#     plt.colorbar()
#     # plt.contour(wr,wi,zz,levels=20)
#     plt.axhline(0,c="k",lw=0.5,linestyle="--")
#     plt.axvline(Omega_ci,c="k",lw=0.5,linestyle="--")
#     # plt.show()


# disp_all = []

# ky_start = 25.0
# kl_start = 8.0

# ky_min = 22.0
# ky_max = 25.0

# kl_min = 8.0
# kl_max = 9.5

# # Sample resolution
# N_ky = 3
# N_kl = 3

# # Prepare scan paths
# path1_ky = np.linspace(ky_start, ky_min, N_ky)   # ky ↓, kl fixed
# path1_kl = np.full_like(path1_ky, kl_start)

# path2_ky = np.full(N_kl, ky_min)                 # ky fixed, kl ↑
# path2_kl = np.linspace(kl_start, kl_max, N_kl)

# path3_ky = np.linspace(ky_min, ky_max, N_ky)     # ky ↑, kl fixed
# path3_kl = np.full_like(path3_ky, kl_max)

# path4_ky = np.full(N_kl, ky_max)                 # ky fixed, kl ↓
# path4_kl = np.linspace(kl_max, kl_start, N_kl)

# # Combine into a single path
# ky_path = np.concatenate([path1_ky, path2_ky, path3_ky, path4_ky])
# kl_path = np.concatenate([path1_kl, path2_kl, path3_kl, path4_kl])

# w0_temp = w0_list.copy()
# for wky, wkl in zip(ky_path, kl_path):
#     wparam = [wky, wkl, debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt,
#               flag_electron, flag_ion]
#     plot_complex_w_plane(wparam)
#     # for i, w0 in enumerate(w0_temp):
#     #     eigenroot, ier = findroot_nearby(func=dispersion_relation,xinit=w0,param=wparam)
#     #     if ier == 0:
#     #         print("A root =",eigenroot)
#     #         w0_temp[i] = eigenroot
#     #     if ier == 1:
#     #         print("Cannot find a root. ierr=",ier)
#     #     plt.scatter(eigenroot.real,eigenroot.imag,marker="+",c="cyan")
#     plt.show()


# In[7]:


print(disp_mode[:,0,:])
print(disp_mode[:,-1,:])

omega_0 = disp_mode[0,:,2] + 1j * disp_mode[0,:,3]
omega_1 = disp_mode[1,:,2] + 1j * disp_mode[1,:,3]
diff_omega_01 = omega_0 - omega_1
diff_omega_10 = omega_1 - omega_0

# 位相を計算
arg_01 = np.unwrap(np.angle(diff_omega_01))
arg_10 = np.unwrap(np.angle(diff_omega_10))
plt.plot(arg_01)
plt.plot(arg_10)
plt.show()

# eigenvalue vorticity
darg_01 = np.diff(arg_01)
darg_10 = np.diff(arg_10)
EV_01 = np.sum(darg_01) / (2*np.pi)
EV_10 = np.sum(darg_10) / (2*np.pi)

print("Eigenvalue vorticity (0,1) =", EV_01)
print("Eigenvalue vorticity (1,0) =", EV_10)
print("EWN (Exceptional Winding Number) =", EV_01+EV_10)


# In[ ]:





# In[ ]:





# In[8]:


# -----------------------------------------------
# Rectangle scan in (ky, kl):
# (28,8) → (25,8) → (25,9.5) → (28,9.5) → (28,8)
# -----------------------------------------------

disp_all = []

ky_start = 28.0
kl_start = 8.0

ky_min = 25.0
ky_max = 28.0

kl_min = 8.0
kl_max = 9.5

# Sample resolution
N_ky = 1200
N_kl = 1200

# Prepare scan paths
path1_ky = np.linspace(ky_start, ky_min, N_ky)   # ky ↓, kl fixed
path1_kl = np.full_like(path1_ky, kl_start)

path2_ky = np.full(N_kl, ky_min)                 # ky fixed, kl ↑
path2_kl = np.linspace(kl_start, kl_max, N_kl)

path3_ky = np.linspace(ky_min, ky_max, N_ky)     # ky ↑, kl fixed
path3_kl = np.full_like(path3_ky, kl_max)

path4_ky = np.full(N_kl, ky_max)                 # ky fixed, kl ↓
path4_kl = np.linspace(kl_max, kl_start, N_kl)

# Combine into a single path
ky_path = np.concatenate([path1_ky, path2_ky, path3_ky, path4_ky])
kl_path = np.concatenate([path1_kl, path2_kl, path3_kl, path4_kl])

# -----------------------------------------------
# Perform scan
# -----------------------------------------------

for w0_ref in w0_list:

    w0 = w0_ref

    for wky, wkl in zip(ky_path, kl_path):

        wparam = [wky, wkl, debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt,
                  flag_electron, flag_ion]

        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)

        if ier == 1:
            eigenroot, ier = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier == 1:
                print("Root search failed at: ", wky, wkl, " init=", w0)

        disp_all.append([wky, wkl, eigenroot.real, eigenroot.imag])

        # update initial guess
        w0 = eigenroot


# Convert to NumPy
disp_all = np.array(disp_all)
# -----------------------------------------------
# Plot results
# -----------------------------------------------

n_mode=len(w0_list)
n_path=len(ky_path)
disp_mode = disp_all.reshape(n_mode,n_path,4)
print(n_path, disp_all.shape, disp_mode.shape)


plt.scatter(ky_path,kl_path, c=np.arange(len(ky_path)), cmap="viridis", s=10)
plt.show()
plt.plot(ky_path)
plt.plot(kl_path)
plt.show()

plt.figure(figsize=(6,4))
for i in range(n_mode):
    plt.plot(disp_mode[i,:,2])
plt.xlabel("ky")
plt.ylabel("omega_r")
plt.title("Real frequency vs ky")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
for i in range(n_mode):
    plt.plot(disp_mode[i,:,3])
plt.xlabel("ky")
plt.ylabel("gamma")
plt.title("Growth rate vs ky")
plt.grid(True)
plt.show()


# In[9]:


print(disp_mode[:,0,:])
print(disp_mode[:,-1,:])

omega_0 = disp_mode[0,:,2] + 1j * disp_mode[0,:,3]
omega_1 = disp_mode[1,:,2] + 1j * disp_mode[1,:,3]
diff_omega_01 = omega_0 - omega_1
diff_omega_10 = omega_1 - omega_0

# 位相を計算
arg_01 = np.unwrap(np.angle(diff_omega_01))
arg_10 = np.unwrap(np.angle(diff_omega_10))
plt.plot(arg_01)
plt.plot(arg_10)
plt.show()

# eigenvalue vorticity
darg_01 = np.diff(arg_01)
darg_10 = np.diff(arg_10)
EV_01 = np.sum(darg_01) / (2*np.pi)
EV_10 = np.sum(darg_10) / (2*np.pi)

print("Eigenvalue vorticity (0,1) =", EV_01)
print("Eigenvalue vorticity (1,0) =", EV_10)
print("EWN (Exceptional Winding Number) =", EV_01+EV_10)


# In[10]:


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

    # def scan_point(self, ky, kl, dispersion_relation, params_base):
    #     # 初期値を取得
    #     w0 = self.get_initial_guess(ky, kl)
    #     # root finder
    #     wparam = [ky, kl] + params_base
    #     eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)
    #     if ier == 0:
    #         self.add_point(ky, kl, eigenroot.real, eigenroot.imag)
    #         return eigenroot
    #     else:
    #         eigenroot, ier2 = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
    #         if ier2 == 0:
    #             self.add_point(ky, kl, eigenroot.real, eigenroot.imag)
    #             return eigenroot
    #         if ier2 == 1:
    #             print(f"Failed at ky={ky}, kl={kl}")
    #             return None
    def scan_point(self, ky, kl, dispersion_relation, params_base):
        # Use previous eigenvalue for initial guess
        w0 = self.w0_ref
        # root finder
        wparam = [ky, kl] + params_base
        eigenroot, ier = findroot(func=dispersion_relation, xinit=w0, param=wparam)
        if ier == 0:
            self.add_point(ky, kl, eigenroot.real, eigenroot.imag)
            self.w0_ref = eigenroot
            return eigenroot
        else:
            eigenroot, ier2 = findroot_nearby(func=dispersion_relation, xinit=w0, param=wparam)
            if ier2 == 0:
                self.add_point(ky, kl, eigenroot.real, eigenroot.imag)
                self.w0_ref = eigenroot
                return eigenroot
            if ier2 == 1:
                print(f"Failed at ky={ky}, kl={kl}")
                return None

def scan_spiral(scanner, ky_vals, kl_vals, dispersion_relation, params_base):

    # ky_vals: 昇順 or 降順どちらでもOK
    ky_vals = np.array(sorted(ky_vals))
    kl_vals = np.array(sorted(kl_vals))

    left = 0
    right = len(ky_vals) - 1
    bottom = 0
    top = len(kl_vals) - 1

    # while left <= right and bottom <= top:
    progress=0; total_layers = min(len(ky_vals), len(kl_vals)) // 2 + 1
    while left <= right and bottom <= top:
        if progress%(total_layers//10) == 0:
            print(progress,total_layers)
        progress = progress + 1

        for loop in range(2):
            # 1. ky decreasing, kl fixed @ kl_vals[bottom]
            kl = kl_vals[bottom]
            for i in range(right, left - 1, -1):
                ky = ky_vals[i]
                scanner.scan_point(ky, kl, dispersion_relation, params_base)

            # 2. ky fixed @ ky_vals[left], kl increasing
            ky = ky_vals[left]
            for j in range(bottom + 1, top + 1):
                kl = kl_vals[j]
                scanner.scan_point(ky, kl, dispersion_relation, params_base)

            # 3. kl fixed @ kl_vals[top], ky increasing
            if bottom != top:
                kl = kl_vals[top]
                for i in range(left + 1, right + 1):
                    ky = ky_vals[i]
                    scanner.scan_point(ky, kl, dispersion_relation, params_base)

            # 4. ky fixed @ ky_vals[right], kl decreasing
            if left != right:
                ky = ky_vals[right]
                for j in range(top - 1, bottom, -1):
                    kl = kl_vals[j]
                    scanner.scan_point(ky, kl, dispersion_relation, params_base)

        # shrink boundary
        left += 1
        right -= 1
        bottom += 1
        top -= 1


# ky, kl の範囲設定
# ky_min=22.0
# ky_max=25.0
# kl_min=7.0
# kl_max=9.5
ky_EP = 23.25012
kl_EP = 8.567345
omega_EP = 633.2 + 50.5j
ky_min = ky_EP * 0.9
ky_max = ky_EP * 1.1
kl_min = kl_EP * 0.9
kl_max = kl_EP * 1.1
N_ky=100
N_kl=100
ky_vals = np.linspace(ky_min, ky_max, N_ky)
kl_vals = np.linspace(kl_min, kl_max, N_kl)

scanner_list = []
for w0 in w0_list:
    params_base = [debye2, rho_star, ms, es, ns, Ts, R_Ln, R_Lt, flag_electron, flag_ion]
    param_init = [ky_max, kl_min] + params_base
    scanner = DispersionScanner(w0_ref=w0, param_init=param_init)
    scan_spiral(scanner, ky_vals, kl_vals, dispersion_relation, params_base)
    print(scanner.df)
    scanner_list.append(scanner)


# In[11]:


# import plotly.graph_objs as go
# import plotly.io as pio
# pio.renderers.default = "notebook"

# df0 = scanner_list[0].df
# df1 = scanner_list[1].df
# print(df0)
# # モード0 scatter
# fig = go.Figure()

# fig.add_trace(go.Scatter3d(
#     x=df0["ky"],
#     y=df0["kl"],
#     z=df0["omega_r"],
#     mode='markers',
#     marker=dict(size=2, color=df0["omega_r"], colorscale='Blues'),
#     name='Mode 0 Re(ω)'
# ))

# # モード1 scatter
# fig.add_trace(go.Scatter3d(
#     x=df1["ky"],
#     y=df1["kl"],
#     z=df1["omega_r"],
#     mode='markers',
#     marker=dict(size=2, color=df1["omega_r"], colorscale='Oranges'),
#     name='Mode 1 Re(ω)'
# ))

# fig.update_layout(
#     title="Scatter plot of Re(ω) values (Raw Data Points)",
#     scene=dict(
#         xaxis_title="ky",
#         yaxis_title="kl",
#         zaxis_title="Re(ω)"
#     ),
#     width=800,
#     height=650
# )

# fig.show()


# In[14]:


# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

# fig = plt.figure(figsize=(8,4),dpi=150)

# # =====================
# # (A) Real frequency
# # =====================
# ax1 = fig.add_subplot(1, 2, 1, projection='3d')
# sc1 = ax1.scatter(
#     df0["ky"], df0["kl"], df0["omega_r"],
#     c=df0["omega_r"], s=4, cmap="viridis"
# )
# # sc1.set_rasterized(True)
# ax1.set_title(r"(a) Frequency $\omega_\mathrm{r} = \mathrm{Re}[\omega]$", fontsize=12)
# ax1.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
# ax1.set_ylabel(r"$k_\parallel R$")
# ax1.set_zlabel(r"$\omega_\mathrm{r}$")
# # fig.colorbar(sc1, ax=ax1, shrink=0.6)

# # =====================
# # (B) Growth rate gamma
# # =====================
# ax2 = fig.add_subplot(1, 2, 2, projection='3d')
# sc2 = ax2.scatter(
#     df0["ky"], df0["kl"], df0["gamma"],
#     c=df0["gamma"], s=4, cmap="plasma"
# )
# # sc2.set_rasterized(True)
# ax2.set_title(r"(b) Growth rate $\gamma = \mathrm{Im}[\omega]$", fontsize=12)
# ax2.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
# ax2.set_ylabel(r"$k_\parallel R$")
# ax2.set_zlabel(r"$\gamma$")
# # fig.colorbar(sc2, ax=ax2, shrink=0.6)

# fig.tight_layout()
# fig.savefig("pdf/fig07b.pdf",dpi=150,bbox_inches="tight")
# plt.show()


# In[13]:


import pickle
with open('./data/fig07_spiral_scan.pkl', 'wb') as f:
    pickle.dump(scanner_list, f)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




