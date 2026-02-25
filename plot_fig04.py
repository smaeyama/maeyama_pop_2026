#!/usr/bin/env python
# coding: utf-8

# In[1]:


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



# In[2]:


with open('./data/fig04_param.pkl', 'rb') as f:
    param = pickle.load(f)
print(type(param))
print(param)
ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion = param

with open('./data/fig04_ky_scan.pkl', 'rb') as f:
    df_list_ky_scan = pickle.load(f)
print(type(df_list_ky_scan))
for df in df_list_ky_scan:
    print(type(df))
    print(df.shape)
    print(df)


# In[3]:


fig = plt.figure(figsize=(4,3),dpi=150)
ax = fig.add_subplot(111)
for i, df in enumerate(df_list_ky_scan):
    # wdf = df[df["gamma"]>-0.005] # Plot only unstable solution
    wdf = df[df["gamma"]/np.sqrt(df["gamma"]**2+df["omega_r"]**2)>-0.5] # Plot only unstable solution
    wdf = wdf[wdf["ky"]>0.1]
    if i < 2:
        ax.plot(wdf["ky"],wdf["omega_r"])
    else:
        ax.plot(wdf["ky"],wdf["omega_r"])#,c="C02")
# ax.set_title(r"Electron temperature gradient mode")
ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Real frequency $\omega_r [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
# ax.set_ylim(-3,60)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()    # 上側に新しい x 軸を作成
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")  # 軸ラベル（例えば電子スケール）
ax.grid(lw=0.5)
ax.legend(["ITG","ETG","IBW"],loc="lower left")
plt.show()

fig = plt.figure(figsize=(4,3),dpi=150)
ax = fig.add_subplot(111)
vmax = 0.0
for i, df in enumerate(df_list_ky_scan):
    # wdf = df[df["gamma"]>-0.005] # Plot only unstable solution
    wdf = df[df["gamma"]/np.sqrt(df["gamma"]**2+df["omega_r"]**2)>-0.05] # Plot only unstable solution
    if i < 2:
        ax.plot(wdf["ky"],wdf["gamma"])
    else:
        ax.plot(wdf["ky"],wdf["gamma"])#,c="C02")
    vmax = max(vmax, df["gamma"].max())
ax.set_xlabel(r"Perpendicular wavenumber $k_\perp \rho_{ti}$")
ax.set_ylabel(r"Linear growthrate $\gamma [v_{ti}/R]$")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(None,None)
ax.set_ylim(-vmax,vmax)
ax.set_yscale("log")
ax.set_ylim(1e-3*vmax,vmax)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()    # 上側に新しい x 軸を作成
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_\perp \rho_{te}$")  # 軸ラベル（例えば電子スケール）
ax.grid(lw=0.5)
ax.legend(["ITG","ETG","IBW"])
plt.show()


# In[4]:


legend = ["ITG", "ETG", r"IBW($\Omega_\mathrm{ci}$)", r"IBW($2\Omega_\mathrm{ci}$)"]
linestyle = ["--","-",":","-."]

fig = plt.figure(figsize=(6,2.4),dpi=600)
ax = fig.add_subplot(121)
for i, df in enumerate(df_list_ky_scan):
    wdf = df[df["gamma"]>-0.01] # Plot only unstable solution
    wdf = wdf[wdf["ky"]>0.1]
    ax.plot(wdf["ky"],wdf["omega_r"],linestyle[i])
ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{ti}$")
ax.set_ylabel(r"Real frequency $\omega_\mathrm{r}$ [$v_\mathrm{ti}/R$]")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(0.2,250)
ax.set_ylim(-100,2000)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_y \rho_\mathrm{te}$")
ax2.set_xscale("log")
ax.grid(lw=0.5)
ax.legend(legend,loc="lower left", bbox_to_anchor=(0,0.08))
# plt.show()

ax = fig.add_subplot(122)
vmax = 0.0
for i, df in enumerate(df_list_ky_scan):
    wdf = df[df["gamma"]>-0.01] # Plot only unstable solution
    wdf = wdf[wdf["ky"]>0.1]
    ax.plot(wdf["ky"],wdf["gamma"],linestyle[i])
    vmax = max(vmax, df["gamma"].max())
ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{ti}$")
ax.set_ylabel(r"Linear growthrate $\gamma$ [$v_\mathrm{ti}/R$]")
ax.axhline(0,lw=0.5,c="k",dashes=(4,2))
ax.set_xscale("log")
ax.set_xlim(0.2,250)
ax.set_ylim(-vmax,vmax)
ax.set_yscale("log")
# ax.set_ylim(1e-3*vmax,vmax)
ax.set_ylim(0.03,30)
# --- x2 軸を追加 ---
scale_factor = 1/np.sqrt(ms[1]*Ts[1]/(ms[0]*Ts[0]))
ax2 = ax.twiny()
x1_min, x1_max = ax.get_xlim()
ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
ax2.set_xlabel(r"$k_y \rho_\mathrm{te}$")
ax2.set_xscale("log")
ax.grid(lw=0.5)
ax.legend(legend,loc="upper left")
fig.tight_layout()
fig.savefig("pdf/fig04a.pdf",dpi=600,bbox_inches="tight")
plt.show()


# In[5]:


with open('./data/fig04_kykl_scan.pkl', 'rb') as f:
    scanner_list_kykl_scan = pickle.load(f)
print(type(scanner_list_kykl_scan))
for scanner in scanner_list_kykl_scan:
    print(type(scanner))
    print(scanner.param_init)
    print(scanner.w0_ref)
    print(scanner.df)


# In[6]:


from scipy.interpolate import griddata


title = [r"ITG growth rate $\gamma$ vs $k_y$ & $k_\parallel$",
        r"ETG growth rate $\gamma$ vs $k_y$ & $k_\parallel$"]


GAMMA_grid_all = []
for iscan, scanner in enumerate(scanner_list_kykl_scan):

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
    GAMMA_grid_all.append(GAMMA_grid)
    # プロット
    print(scanner.param_init)
    print(scanner.w0_ref)
    plt.figure(figsize=(6,4), dpi=150)
    pcm = plt.pcolormesh(KY, KL, GAMMA_grid, vmin=0, shading='auto', cmap='plasma')
    # plt.xlim(0,5)
    plt.colorbar(pcm, label=r"$\gamma$")
    plt.xlabel(r"$k_y$")
    plt.ylabel(r"$k_\parallel$")
    # plt.title(title[iscan])
    # plt.xscale("log")
    # plt.xlim(1e-1,100)
    # plt.yscale("log")
    # plt.ylim(1e-2,4)
    plt.tight_layout()
    plt.show()


# In[7]:


fig=plt.figure()
ax=fig.add_subplot()
for iscan, scanner in enumerate(scanner_list_kykl_scan):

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

    GAMMA_grid_max = np.max(GAMMA_grid,axis=0)
    # プロット
    print(scanner.param_init)
    print(scanner.w0_ref)

    plt.plot(ky_grid,GAMMA_grid_max)
    # plt.figure(figsize=(6,4), dpi=150)
    # pcm = plt.pcolormesh(KY, KL, GAMMA_grid, vmin=0, shading='auto', cmap='plasma')
    # # plt.xlim(0,5)
    # plt.colorbar(pcm, label=r"$\gamma$")
    # plt.xlabel(r"$k_y$")
    # plt.ylabel(r"$k_\parallel$")
    # # plt.title(title[iscan])
    # # plt.xscale("log")
    # # plt.xlim(1e-1,100)
    # # plt.yscale("log")
    # # plt.ylim(1e-2,4)
plt.legend(["ITG","ETG","IBW(+1)","IBW(+2)","IBW(+2)","IBW(-2)"])
plt.tight_layout()
plt.show()


# In[8]:


from scipy.interpolate import griddata


title = [r"ITG growth rate $\gamma$ vs $k_y$ & $k_\parallel$",
        r"ETG growth rate $\gamma$ vs $k_y$ & $k_\parallel$"]


GAMMA_grid_all = np.array(GAMMA_grid_all)
GAMMA_grid_all_max = np.max(GAMMA_grid_all, axis=0)
print(GAMMA_grid_all.shape, GAMMA_grid_all_max.shape)

plt.figure(figsize=(6,4), dpi=150)
pcm = plt.pcolormesh(KY, KL, GAMMA_grid_all_max, vmin=0, shading='auto', cmap='plasma')
# plt.xlim(0,5)
plt.colorbar(pcm, label=r"$\gamma$")
plt.xlabel(r"$k_y$")
plt.ylabel(r"$k_\parallel$")
# plt.title(title[iscan])
# plt.xscale("log")
# plt.xlim(1e-1,100)
# plt.yscale("log")
# plt.ylim(1e-2,4)
plt.tight_layout()
plt.show()


# In[ ]:




