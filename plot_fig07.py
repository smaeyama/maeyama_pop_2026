#!/usr/bin/env python
# coding: utf-8

# In[5]:


import numpy as np
import matplotlib.pyplot as plt
import pickle
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

plt.style.use('nature_style.txt')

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


# In[6]:


with open('./data/fig07_param.pkl', 'rb') as f:
    param = pickle.load(f)
print(type(param))
print(param)
ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion = param

with open('./data/fig07_loop_scan.pkl', 'rb') as f:
    df_list_loop_scan = pickle.load(f)
print(type(df_list_loop_scan))
for df in df_list_loop_scan:
    print(type(df))
    print(df.shape)
    print(df)


# In[7]:


# segment lengths
N1 = df_list_loop_scan[0].shape[0]//4
boundaries = [N1, 2*N1, 3*N1]

# ----------------------------
# Plot panels
# ----------------------------
fig, (ax_g, ax_w) = plt.subplots(
    2, 1, figsize=(6, 2.4), sharex=True,
    gridspec_kw={'height_ratios':[1, 1]},
    dpi=600
)

# ---- Growth rate panel ----
for i, df in enumerate(df_list_loop_scan):
    ax_g.plot(df["gamma"], '-', markersize=2)
for b in boundaries:
    ax_g.axvline(b, linestyle="--", color='k', lw=0.5)
ax_g.set_ylabel('Growth rate \n'+r'$\gamma$ [$v_\mathrm{ti}/R$]')
ax_g.grid(True, alpha=0.3)

# ---- Real frequency panel ----
for i, df in enumerate(df_list_loop_scan):
    ax_w.plot(df["omega_r"], '-', markersize=2)
for b in boundaries:
    ax_w.axvline(b, linestyle="--", color='k', lw=0.5)
ax_w.set_ylabel('Real frequency \n'+r'$\omega_r$ [$v_\mathrm{ti}/R$]')
ax_w.set_xlabel(r"Scan path by changing the values of $(k_y\rho_\mathrm{ti},k_\parallel R)$")
ax_w.grid(True, alpha=0.3)

ax_g.set_xlim(0,4*N1)
ax_w.set_xticks([0]+boundaries+[4*N1])
ax_w.set_xticklabels([r"$(25,8)$",
                      r"$(22,8)$",
                      r"$(22,9.5)$",
                      r"$(25,9.5)$",
                      r"$(25,8)$"])

fig.tight_layout()
fig.savefig("pdf/fig07a.pdf",dpi=600,bbox_inches="tight")
plt.show()


# In[8]:


with open('./data/fig07_spiral_scan.pkl', 'rb') as f:
    scanner_list_spiral_scan = pickle.load(f)
print(type(scanner_list_spiral_scan))
for scanner in scanner_list_spiral_scan:
    print(type(scanner))
    print(scanner.param_init)
    print(scanner.w0_ref)
    print(scanner.df)


# In[9]:


df0 = scanner_list_spiral_scan[0].df

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(6,2.8),dpi=600)

# =====================
# (A) Real frequency
# =====================
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
sc1 = ax1.scatter(
    df0["ky"], df0["kl"], df0["omega_r"],
    c=df0["omega_r"], s=4, cmap="viridis"
)
sc1.set_rasterized(True)
# ax1.set_title(r"(a) Frequency $\omega_\mathrm{r} = \mathrm{Re}[\omega]$")
ax1.text2D(0.5, 0.93, r"(a) Frequency $\omega_\mathrm{r} = \mathrm{Re}[\omega]$",
           transform=ax1.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax1.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax1.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax1.set_zlabel(r"$\omega_\mathrm{r}$")
ax1.set_yticks([8,8.5,9,9.5])
# ax1.set_zlim(df0["omega_r"].min(),df0["omega_r"].max())
# fig.colorbar(sc1, ax=ax1, shrink=0.6)
ax1.tick_params(axis='x', pad=-3)
ax1.tick_params(axis='y', pad=-2)
ax1.tick_params(axis='z', pad=0)

# =====================
# (B) Growth rate gamma
# =====================
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
sc2 = ax2.scatter(
    df0["ky"], df0["kl"], df0["gamma"],
    c=df0["gamma"], s=4, cmap="plasma"
)
sc2.set_rasterized(True)
# ax2.set_title(r"(b) Growth rate $\gamma = \mathrm{Im}[\omega]$")
ax2.text2D(0.5, 0.93, r"(b) Growth rate $\gamma = \mathrm{Im}[\omega]$",
           transform=ax2.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax2.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax2.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax2.set_zlabel(r"$\gamma$")
ax2.set_yticks([8,8.5,9,9.5])
# ax2.set_zlim(df0["gamma"].min(),df0["gamma"].max())
# fig.colorbar(sc2, ax=ax2, shrink=0.6)
ax2.tick_params(axis='x', pad=-3)
ax2.tick_params(axis='y', pad=-2)
ax2.tick_params(axis='z', pad=0)

fig.tight_layout()
fig.savefig("pdf/fig07b.pdf",dpi=600,bbox_inches="tight")
plt.show()


# ## Evaluate Effective 2×2 Hamiltonian Near an Exceptional Point (EP)

# ### Plot mean and differnece of eigen frequencies
# omega_mean = (omega_0 + omega_1)/2  
# omega_diff = omega_0 - omega_1  
# Note that (omega_diff)^2 becomes single-valued function.

# In[10]:


df0 = scanner_list_spiral_scan[0].df
omega_0 = df0["omega_r"].values + 1j * df0["gamma"].values
df1 = scanner_list_spiral_scan[1].df
omega_1 = df1["omega_r"].values + 1j * df1["gamma"].values
ky = df0["ky"].values
kl = df0["kl"].values
omega_mean = (omega_0 + omega_1)/2
omega_diff = (omega_0 - omega_1)

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,4),dpi=150)

# =====================
# (A) Real frequency
# =====================
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
sc1 = ax1.scatter(
    ky, kl, omega_mean.real,
    c=omega_mean.real, s=4, cmap="viridis"
)
sc1.set_rasterized(True)
ax1.set_title(r"(a) Mean $\mathrm{Re}[\bar{\omega}]$")
ax1.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
ax1.set_ylabel(r"$k_\parallel R$")
ax1.set_zlabel(r"$\omega_\mathrm{r}$")
# fig.colorbar(sc1, ax=ax1, shrink=0.6)

# =====================
# (B) Growth rate gamma
# =====================
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
sc2 = ax2.scatter(
    ky, kl, omega_mean.imag,
    c=omega_mean.imag, s=4, cmap="plasma"
)
sc2.set_rasterized(True)
ax2.set_title(r"(b) Mean $\mathrm{Im}[\bar{\omega}]$")
ax2.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
ax2.set_ylabel(r"$k_\parallel R$")
ax2.set_zlabel(r"$\gamma$")
# fig.colorbar(sc2, ax=ax2, shrink=0.6)

fig.tight_layout()
# fig.savefig("pdf/fig07b.pdf",dpi=150,bbox_inches="tight")
plt.show()


fig = plt.figure(figsize=(6,2.8),dpi=600)

# =====================
# (A) Real frequency
# =====================
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
sc1 = ax1.scatter(
    ky, kl, (omega_diff**2).real,
    c=(omega_diff**2).real, s=4, cmap="viridis"
)
sc1.set_rasterized(True)
# ax1.set_title(r"(a) Squared difference $\mathrm{Re}[\Delta \omega^2]$")
ax1.text2D(0.5, 0.93, r"(a) Squared difference $\mathrm{Re}[\Delta \omega^2]$",
           transform=ax1.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax1.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax1.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax1.set_zlabel(r"$\omega_\mathrm{r}$")
ax1.set_yticks([8,8.5,9,9.5])
# fig.colorbar(sc1, ax=ax1, shrink=0.6)
ax1.tick_params(axis='x', pad=-3)
ax1.tick_params(axis='y', pad=-2)
ax1.tick_params(axis='z', pad=3)

# =====================
# (B) Growth rate gamma
# =====================
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
sc2 = ax2.scatter(
    ky, kl, (omega_diff**2).imag,
    c=(omega_diff**2).imag, s=4, cmap="plasma"
)
sc2.set_rasterized(True)
# ax2.set_title(r"(b) Squared difference $\mathrm{Im}[\Delta \omega^2]$")
ax2.text2D(0.5, 0.93, r"(b) Squared difference $\mathrm{Im}[\Delta \omega^2]$",
           transform=ax2.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax2.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax2.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax2.set_zlabel(r"$\gamma$")
ax2.set_yticks([8,8.5,9,9.5])
# fig.colorbar(sc2, ax=ax2, shrink=0.6)
ax2.tick_params(axis='x', pad=-3)
ax2.tick_params(axis='y', pad=-2)
ax2.tick_params(axis='z', pad=3)

fig.tight_layout()
fig.savefig("pdf/fig07c.pdf",dpi=600,bbox_inches="tight")
plt.show()


# In[11]:


ky_EP = 23.25012
kl_EP = 8.567345
omega_EP = 633.2 + 50.5j

# == Fitting 1 ==: omega_mean - omega_EP ≈ ay*(ky-ky_EP) + al*(kl-kl_EP)
a_fit = np.column_stack([ky-ky_EP, kl-kl_EP]) # shape (N, 2)
b_fit = omega_mean - omega_EP # shape (N)
coef_mean, *_ = np.linalg.lstsq(a_fit, b_fit, rcond=None) # shape (2)
print("Linear fitting coefficient of omega_mean \n", coef_mean)

def omega_mean_linear_fit(ky,kl):
    return omega_EP + coef_mean[0] * (ky-ky_EP) + coef_mean[1] * (kl-kl_EP)

# == Fitting 2 ==: (omega_diff)**2 ≈ cy*(ky-ky_EP) + cl*(kl-kl_EP)
a_fit = np.column_stack([ky-ky_EP, kl-kl_EP]) # shape (N, 2)
b_fit = omega_diff**2 # shape (N)
coef_diffsq, *_ = np.linalg.lstsq(a_fit, b_fit, rcond=None) # shape (2)
print("Linear fitting coefficient of omega_mean \n", coef_diffsq)

def omega_diffsq_linear_fit(ky,kl):
    return coef_diffsq[0] * (ky-ky_EP) + coef_diffsq[1] * (kl-kl_EP)

def omega_linear_fit(ky,kl):
    omega_mean_lin = omega_mean_linear_fit(ky,kl)
    omega_diffsq_lin = omega_diffsq_linear_fit(ky,kl)
    omega_diff_lin = np.sqrt(omega_diffsq_lin)
    omega_0_lin = omega_mean_lin + omega_diff_lin/2
    omega_1_lin = omega_mean_lin - omega_diff_lin/2
    return omega_0_lin, omega_1_lin


# In[12]:


wky = np.linspace(ky.min(),ky.max(),100)
wkl = np.linspace(kl.min(),kl.max(),100)
wky2, wkl2 = np.meshgrid(wky, wkl)
omega_0_lin, omega_1_lin = omega_linear_fit(wky2,wkl2)

fig = plt.figure(figsize=(6,2.8),dpi=600)

# =====================
# (A) Real frequency
# =====================
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
vmax=max(omega_0_lin.real.max(),omega_1_lin.real.max())
vmin=min(omega_0_lin.real.min(),omega_1_lin.real.min())
# surf1a = ax1.plot_surface(
#     wky2, wkl2, omega_0_lin.real,
#     rstride=1, cstride=1,
#     linewidth=0, antialiased=False, cmap="viridis", vmax=vmax, vmin=vmin
# )
# surf1a.set_rasterized(True)
# surf1b = ax1.plot_surface(
#     wky2, wkl2, omega_1_lin.real,
#     rstride=1, cstride=1,
#     linewidth=0, antialiased=False, cmap="viridis", vmax=vmax, vmin=vmin
# )
# surf1b.set_rasterized(True)

sc1a = ax1.scatter(
    wky2, wkl2, omega_0_lin.real,
    c=omega_0_lin.real, s=4, cmap="viridis", vmax=vmax, vmin=vmin
)
sc1a.set_rasterized(True)
sc1b = ax1.scatter(
    wky2, wkl2, omega_1_lin.real,
    c=omega_1_lin.real, s=4, cmap="viridis", vmax=vmax, vmin=vmin
)
sc1b.set_rasterized(True)

# ax1.set_title(r"(a) Frequency $\omega_\mathrm{r} = \mathrm{Re}[\omega]$")
ax1.text2D(0.5, 0.93, r"(a) Model frequency $\mathrm{Re}[\omega_{\pm}]$",
           transform=ax1.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax1.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax1.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax1.set_zlabel(r"$\omega_\mathrm{r}$")
ax1.set_yticks([8,8.5,9,9.5])
# ax1.set_zlim(df0["omega_r"].min(),df0["omega_r"].max())
# fig.colorbar(sc1, ax=ax1, shrink=0.6)
ax1.tick_params(axis='x', pad=-3)
ax1.tick_params(axis='y', pad=-2)
ax1.tick_params(axis='z', pad=2)


# =====================
# (B) Growth rate gamma
# =====================
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
vmax=max(omega_0_lin.imag.max(),omega_1_lin.imag.max())
vmin=min(omega_0_lin.imag.min(),omega_1_lin.imag.min())
# surf2a = ax2.plot_surface(
#     wky2, wkl2, omega_0_lin.imag,
#     rstride=1, cstride=1,
#     linewidth=0, antialiased=False, cmap="plasma", vmax=vmax, vmin=vmin
# )
# surf2a.set_rasterized(True)
# surf2b = ax2.plot_surface(
#     wky2, wkl2, omega_1_lin.imag,
#     rstride=1, cstride=1,
#     linewidth=0, antialiased=False, cmap="plasma", vmax=vmax, vmin=vmin
# )
# surf2b.set_rasterized(True)

sc2b = ax2.scatter(
    wky2, wkl2, omega_1_lin.imag,
    c=omega_1_lin.imag, s=4, cmap="plasma", vmax=vmax, vmin=vmin
)
sc2b.set_rasterized(True)
sc2a = ax2.scatter(
    wky2, wkl2, omega_0_lin.imag,
    c=omega_0_lin.imag, s=4, cmap="plasma", vmax=vmax, vmin=vmin
)
sc2a.set_rasterized(True)

# ax2.set_title(r"(b) Growth rate $\gamma = \mathrm{Im}[\omega]$")
ax2.text2D(0.5, 0.93, r"(b) Model growth rate $\mathrm{Im}[\omega_{\pm}]$",
           transform=ax2.transAxes,
           fontsize=9,
           ha='center', va='bottom')
ax2.set_xlabel(r"$k_y\rho_\mathrm{ti}$",labelpad=-5)
ax2.set_ylabel(r"$k_\parallel R$",labelpad=-3)
# ax2.set_zlabel(r"$\gamma$")
ax2.set_yticks([8,8.5,9,9.5])
# ax2.set_zlim(df0["gamma"].min(),df0["gamma"].max())
ax2.tick_params(axis='x', pad=-3)
ax2.tick_params(axis='y', pad=-2)
ax2.tick_params(axis='z', pad=0)

fig.tight_layout()
# fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.05, wspace=0.2)
fig.savefig("pdf/fig07d.pdf",dpi=600,bbox_inches="tight")
plt.show()


# In[ ]:




