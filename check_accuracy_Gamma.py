#!/usr/bin/env python
# coding: utf-8

# ### Check accuracy of Gamma_n(x) = I_n(x)*exp(-x)

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from eigen_value_problem import Gamma
from scipy.special import ive
import jax
# Enable 64-bit precision for JAX
jax.config.update("jax_enable_x64", True)
from tensorflow_probability.substrates.jax.math import bessel_ive

n = 14  # Order of the function
x = np.linspace(0, 1000, 4000)  # Points at which to evaluate

# --- Implementation comparison ---
g1 = Gamma(n, x, asymptotic_max=10)  # custom
g2 = ive(n, x)                      # Scipy
g3 = bessel_ive(n, x)               # TFP


# Plot all three implementations to compare them visually
plt.plot(x, g1, ".-", label="Gamma")
plt.plot(x, g2, "--", label="Scipy ive")
plt.plot(x, g3, "-.", label="TFP bessel_ive")
plt.legend()
plt.show()


# In[2]:


# Compute relative errors between each pair of results
rel_err_21 = (g2 - g1)[1:] / g1[1:]   # (Scipy - Gamma) / Gamma
rel_err_31 = (g3 - g1)[1:] / g1[1:]   # (TFP - Gamma) / Gamma
rel_err_12 = (g1 - g2)[1:] / g2[1:]   # (Gamma - Scipy) / Scipy
rel_err_32 = (g3 - g2)[1:] / g2[1:]   # (TFP - Scipy) / Scipy
rel_err_13 = (g1 - g3)[1:] / g3[1:]   # (Gamma - TFP) / TFP
rel_err_23 = (g2 - g3)[1:] / g3[1:]   # (Scipy - TFP) / TFP

# You can uncomment the following to plot other relative errors:
# plt.plot(x[1:], rel_err_21, "-")  # Scipy vs Gamma
# plt.plot(x[1:], rel_err_31, ":")  # TFP vs Gamma
# plt.plot(x[1:], rel_err_12, "-")  # Gamma vs Scipy
# plt.plot(x[1:], rel_err_32, ":")  # TFP vs Scipy

# Plot relative errors between Gamma and TFP, and Scipy and TFP
plt.plot(x[1:], rel_err_13, "-")  # Gamma vs TFP
plt.plot(x[1:], rel_err_23, ":")  # Scipy vs TFP
plt.show()


# In[ ]:




