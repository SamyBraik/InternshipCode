#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import SyntheticVelocityGPU as sv
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.special as spe
import numpy as np
from scipy.stats import norm
import meshio


# In[2]:


torch.cuda.empty_cache()


# In[3]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# In[ ]:


# =============================================================================
# Mesh
# =============================================================================
L  = torch.pi/6      # length of the periodic box
nx = 100            # number of points in the x direction
ny = 100            # number of points in the y direction
nz = 100            # number of points in the z direction

x_lin   = torch.linspace( 0, L, nx , device=device)
y_lin   = torch.linspace( 0, L, ny , device=device)
z_lin   = torch.linspace( 0, L, nz , device=device)
xx, yy, zz  = torch.meshgrid( x_lin, y_lin, z_lin, indexing = "ij")

points = torch.stack([
    xx.reshape(-1), 
    yy.reshape(-1), 
    zz.reshape(-1)], 
    axis=1).to(device)


# In[5]:


# =============================================================================
# Turbulence parameters
# =============================================================================
nb_modes    = 600

#DIT
u_rms       = torch.tensor(0.222, device=device)
Lt          = torch.tensor(0.024, device=device)
kt          = 1.5*(u_rms**2) #because we suppose the flow isotropic
visc        = torch.tensor(1.8e-5, device=device)
max_l_scale = 1.0  
min_l_scale = 0.01 
kappa_min   = 2 * torch.pi / max_l_scale
kappa_max   = 2 * torch.pi / min_l_scale
     
C_G         = 2.0
dmax = torch.max(torch.tensor([L/nx, L/ny, L/nz], device=device))

epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)


# In[6]:


print("kappa_max :",kappa_max)  
print("kappa_min :",kappa_min)
print("kappa_kolmogorov (êta):", kappa_kol.item())
print("taylor micro-scale:", 2*torch.pi / taylormicro.item())
# print("taylor micro-scale approx:", 2*torch.pi / taylormicroprime.item())
print("kappa cutoff:", kappa_cut.item())


# In[ ]:


class MyModel(nn.Module):
    def __init__(self, nb_modes):
        super().__init__()
        self.phi = nn.Parameter(torch.rand(nb_modes, 1) * torch.pi)    
        self.theta = nn.Parameter(torch.arccos(1-2*torch.rand(nb_modes,1)))       
        self.alpha = nn.Parameter(torch.rand(nb_modes, 1) * 2 * torch.pi)   
        
        self.register_parameter('phi_param', self.phi)
        self.register_parameter('theta_param', self.theta)
        self.register_parameter('alpha_param', self.alpha)

        self.psi = torch.distributions.Uniform(low=0., high=2 * torch.pi).sample((nb_modes, 1))

    def forward(self):
        phi = self.phi.to(points.device)
        theta = self.theta.to(points.device)
        alpha = self.alpha.to(points.device)
        psi = self.psi.to(points.device)
        
        phi = torch.pi * torch.sigmoid(phi)
        theta = torch.pi * torch.sigmoid(theta)
        alpha = 2 * torch.pi * torch.sigmoid(alpha)

        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)

        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        cos_alpha = torch.cos(alpha)
        sin_alpha = torch.sin(alpha)

        sigma1 = cos_phi * cos_theta * cos_alpha - sin_phi * sin_alpha
        sigma2 = sin_phi * cos_theta * cos_alpha + cos_phi * sin_alpha
        sigma3 = -sin_theta * cos_alpha
        sigma = torch.stack([sigma1, sigma2, sigma3], dim=1).reshape((nb_modes, 3))

        kappa1 = sin_theta * cos_phi
        kappa2 = sin_theta * sin_phi
        kappa3 = cos_theta
        kappa = torch.stack([kappa1, kappa2, kappa3], dim=1).reshape((nb_modes, 3))

        output = sv.synthetic_velocity(
            points,
            nb_modes,
            C_G,
            dmax,
            kappa_min,
            kappa_max,
            kt,
            Lt,
            psi,
            kappa,
            sigma,
            visc
        )

        return output


# In[8]:




def spectrum_loss(E_rec: torch.Tensor, E_theory: torch.Tensor, alpha: float = 1e-3) -> torch.Tensor:
    mse_loss = torch.mean((E_rec - E_theory) ** 2)

    second_diff = E_rec[:-2] - 2 * E_rec[1:-1] + E_rec[2:]
    smoothness = torch.mean(second_diff ** 2)

    return mse_loss + alpha * smoothness


def flatness_loss(delta_u, target_flatness=None):
    mean = delta_u.mean(dim=-1, keepdim=True)
    x_centered = delta_u - mean
    var = (x_centered ** 2).mean(dim=-1)
    var = torch.clamp(var, min=1e-6)
    kurt = (x_centered ** 4).mean(dim=-1) / (var ** 2)

    if target_flatness is None:
        return -kurt.mean() 
    else:
        return ((kurt - target_flatness)**2).mean() 
    


# In[9]:


model = MyModel(nb_modes).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,          
    patience=50,         
    threshold=1e-3,         
    min_lr=1e-6,           
    cooldown=10        
)


# In[ ]:


loss_history = []
flat_long_history = []
flat_trans_history = []
spec_loss_history = []

for epoch in range(1_001):
    optimizer.zero_grad()

    output = model()

    output = output.reshape( ( nx, ny, nz, 3 ) )

    us_x    = output[ ..., 0 ]
    us_y    = output[ ..., 1 ]
    us_z    = output[ ..., 2 ]  

    #Velocity increments
    us_x_mean   = us_x.mean()
    us_y_mean   = us_y.mean()
    us_z_mean   = us_z.mean()

    incr_list, long_list, trans_list = sv.velocity_increments(
    us_x, 
    us_y,
    us_z, 
    (dmax, dmax, dmax), 
    r_start = 0, 
    r_end   = L, 
    r_steps = nx)

    incr_value = incr_list[2]

    long_increments = long_list[incr_value]
    long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

    trans_increments = trans_list[incr_value]
    trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)

    wave_numbers, tke_spectrum, tkespecsmooth, knyquist = sv.compute_tke_spectrum( 
    us_x,
    us_y,
    us_z,
    L,
    nx)

    epsilon   = (kt**1.5) / Lt
    kappa_kol = (epsilon / visc**3).pow(0.25)

    real_spectrum = sv.energy_spectrum( 
        wave_numbers, 
        kt, 
        Lt, 
        kappa_kol )

    tkespecsmooth = F.normalize(tkespecsmooth, dim=0)
    real_spectrum = F.normalize(real_spectrum, dim=0)

    flat_long = flatness_loss(long_increments, target_flatness=15.0)
    flat_trans = flatness_loss(trans_increments,target_flatness=15.0)
    spec_loss = spectrum_loss(E_rec=tkespecsmooth, E_theory=real_spectrum, alpha=5.)

    loss = flat_long + flat_trans + 1e3 * spec_loss \
         + 1e2 * torch.nn.functional.mse_loss((us_y**2).mean(), torch.tensor(0.222**2,device=device)) \
         + 1e2 * torch.nn.functional.mse_loss((us_z**2).mean(), torch.tensor(0.222**2,device=device)) \
         + 1e2 * torch.nn.functional.mse_loss((us_x**2).mean(), torch.tensor(0.222**2,device=device))


    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    loss_history.append(loss.item())
    flat_long_history.append(flat_long.item())
    flat_trans_history.append(flat_trans.item())
    spec_loss_history.append(1e3*spec_loss.item())

    scheduler.step(loss.item())


    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]['lr']:.2e}")


# In[ ]:
torch.save(model.state_dict(), "learned_angles.pth")

plt.figure(figsize=(8, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss principale")
plt.grid(True)
plt.tight_layout()
plt.show()


# In[12]:


plt.figure(figsize=(8, 4))
plt.plot(flat_long_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss longitudinal")
plt.grid(True)
plt.tight_layout()
plt.show()


# In[13]:


plt.figure(figsize=(8, 4))
plt.plot(flat_trans_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss transverse")
plt.grid(True)
plt.tight_layout()
plt.show()


# In[14]:


plt.figure(figsize=(8, 4))
plt.plot(spec_loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss spectre")
plt.grid(True)
plt.tight_layout()
plt.show()


# In[15]:


#Output from the learned angles
output = model()

output = output.reshape( ( nx, ny, nz, 3 ) )

us_x    = output[ ..., 0 ]
us_y    = output[ ..., 1 ]
us_z    = output[ ..., 2 ]  

#Velocity increments
us_x_mean   = us_x.mean()
us_y_mean   = us_y.mean()
us_z_mean   = us_z.mean()
print(f"Velocity mean computation (expected value : 0.)")
print(f"Mean(us_x)={us_x_mean}")
print(f"Mean(us_y)={us_y_mean}")
print(f"Mean(us_z)={us_z_mean}")

us_x_rms    = torch.sqrt((us_x**2).mean())
us_y_rms    = torch.sqrt((us_y**2).mean())
us_z_rms    = torch.sqrt((us_z**2).mean())
print(f"\nRMS computation (expected value : {u_rms})")
print(f"RMS(us_x)={us_x_rms}")
print(f"RMS(us_y)={us_y_rms}")
print(f"RMS(us_z)={us_z_rms}")

incr_list, long_list, trans_list = sv.velocity_increments(
us_x, 
us_y,
us_z, 
(dmax, dmax, dmax), 
r_start = 0, 
r_end   = L, 
r_steps = nx)

incr_value = incr_list[2]

long_increments = long_list[incr_value]
long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

trans_increments = trans_list[incr_value]
trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)


data = long_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    long_increments.cpu().detach().numpy(), 
    bins=100, 
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Longitudinal velocity increments for r ={incr_value}" )
plt.savefig("VelIncrAngles4.1.png")
plt.show()


data = trans_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    trans_increments.cpu().detach().numpy(), 
    bins=100, 
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Transverse velocity increments for r ={incr_value}" )
plt.savefig("VelIncrAngles4.2.png")
plt.show()


# In[17]:



# In[ ]:


# =============================================================================
# Energy spectrum comparison
# =============================================================================
import numpy as np 

wave_numbers, tke_spectrum, tkespecsmooth, knyquist = sv.compute_tke_spectrum( 
    us_x,
    us_y,
    us_z,
    L,
    nx)

epsilon   = (kt**1.5) / Lt
kappa_kol = (epsilon / visc**3).pow(0.25)

real_spectrum = sv.energy_spectrum( 
    wave_numbers, 
    kt, 
    Lt, 
    kappa_kol )

tkespecsmooth = tkespecsmooth / real_spectrum.sum()
real_spectrum = real_spectrum / real_spectrum.sum()

plt.figure()

# Kolmogorov -5/3 slope line starting at k=10^2
k = wave_numbers.cpu().detach().numpy()
k_start = 1e2
mask = k >= k_start

# pick reference energy at k_start
E_start = real_spectrum.cpu().detach().numpy()[np.argmin(np.abs(k - k_start))]

kolmo_line = E_start * (k[mask] / k_start) ** (-5/3)
plt.plot(k[mask], kolmo_line, 'k--', label=r"$k^{-5/3}$")

plt.plot( wave_numbers.cpu().detach().numpy(), tkespecsmooth.cpu().detach().numpy(), label = "Reconstructed spectrum" )
plt.plot( wave_numbers.cpu().detach().numpy(), real_spectrum.cpu().detach().numpy(), label = "Theoretical spectrum" )
plt.xlabel( "Wave number k" )
plt.ylabel( "E(k)" )
plt.yscale("log")
# plt.ylim(10**(-4),10**(-1))
# plt.xlim(0,4000)
plt.xscale("log")

plt.axvline(kappa_min, linestyle=":", label="kappa_min")
plt.axvline(kappa_max, linestyle=":",label="kappa_max", color="red")
plt.axvline(kappa_cut.cpu().detach().numpy(), linestyle=":", label="kappa_cutoff", color="black")
plt.axvline((2*torch.pi / taylormicro.item()), linestyle=":", label="taylor microscale", color="purple")
plt.axvline(kappa_kol.cpu().detach().numpy(), linestyle=":", label="kolmogorov microscale", color="green")

plt.title( "Energy Spectrum Comparison" )
plt.legend()
plt.savefig("EnerSpect.png")
plt.show()


# In[ ]:


# torch.save(model.state_dict(), f"best_model_angles.pth")


# In[ ]:

# =============================================================================
# Angles distributions
# =============================================================================

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

phi_np = model.phi.detach().cpu().numpy().flatten()
theta_np = model.theta.detach().cpu().numpy().flatten()
alpha_np = model.alpha.detach().cpu().numpy().flatten()

# Create x-values for theoretical densities
x_phi = np.linspace(0, np.pi, 500)
x_theta = np.linspace(0, np.pi, 500)
x_alpha = np.linspace(0, 2*np.pi, 500)

# Theoretical densities
phi_density = np.ones_like(x_phi) / np.pi
theta_density = 0.5 * np.sin(x_theta)
alpha_density = np.ones_like(x_alpha) / (2 * np.pi)

plt.figure(figsize=(12, 4))

# φ histogram and density
plt.subplot(1, 3, 1)
sns.histplot(phi_np, kde=True, bins=30, color='blue', stat='density')
plt.plot(x_phi, phi_density, 'k--', label='Uniform[0,π]')
plt.title(r'$\varphi$')
plt.legend()

# θ histogram and density
plt.subplot(1, 3, 2)
sns.histplot(theta_np, kde=True, bins=30, color='green', stat='density')
plt.plot(x_theta, theta_density, 'k--', label=r'$\frac{1}{2} \sin(x)$')
plt.title(r'$\theta$')
plt.legend()

# α histogram and density
plt.subplot(1, 3, 3)
sns.histplot(alpha_np, kde=True, bins=30, color='red', stat='density')
plt.plot(x_alpha, alpha_density, 'k--', label='Uniform[0,2π]')
plt.title(r'$\alpha$')
plt.legend()

plt.tight_layout()
plt.savefig("angles_distribution.png")
plt.show()




"""
# =============================================================================
# Turbulence parameters (Double kinetic energy)
# =============================================================================
nb_modes    = 600

#DIT
u_rms = 0.222 * torch.sqrt(torch.tensor(2.0, device=device))
Lt          = torch.tensor(0.024, device=device)
kt          = 1.5*(u_rms**2) #because we suppose the flow isotropic
visc        = torch.tensor(1.8e-5, device=device)
max_l_scale = 1.0
min_l_scale = 0.01
kappa_min   = 2 * torch.pi / max_l_scale
kappa_max   = 2 * torch.pi / min_l_scale

C_G         = 2.0
dmax = torch.max(torch.tensor([L/nx, L/ny, L/nz], device=device))


epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)


output = model()

output = output.reshape( ( nx, ny, nz, 3 ) )

us_x    = output[ ..., 0 ]
us_y    = output[ ..., 1 ]
us_z    = output[ ..., 2 ]

#Velocity increments
us_x_mean   = us_x.mean()
us_y_mean   = us_y.mean()
us_z_mean   = us_z.mean()
print(f"Velocity mean computation (expected value : 0.)")
print(f"Mean(us_x)={us_x_mean}")
print(f"Mean(us_y)={us_y_mean}")
print(f"Mean(us_z)={us_z_mean}")

us_x_rms    = torch.sqrt((us_x**2).mean())
us_y_rms    = torch.sqrt((us_y**2).mean())
us_z_rms    = torch.sqrt((us_z**2).mean())
print(f"\nRMS computation (expected value : {u_rms})")
print(f"RMS(us_x)={us_x_rms}")
print(f"RMS(us_y)={us_y_rms}")
print(f"RMS(us_z)={us_z_rms}")

incr_list, long_list, trans_list = sv.velocity_increments(
us_x,
us_y,
us_z,
(dmax, dmax, dmax),
r_start = 0,
r_end   = L,
r_steps = nx)

incr_value = incr_list[2]

long_increments = long_list[incr_value]
long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

trans_increments = trans_list[incr_value]
trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)


data = long_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    long_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Longitudinal velocity increments for r ={incr_value}" )
plt.savefig("DoubleKinetic4.1.png")
plt.show()


data = trans_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    trans_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Transverse velocity increments for r ={incr_value}" )
plt.savefig("DoubleKinetic4.2.png")
plt.show()



torch.cuda.empty_cache()



# =============================================================================
# Turbulence parameters (Double box size)
# =============================================================================

L  = 2* torch.pi/6      # length of the periodic box
nx = 100            # number of points in the x direction
ny = 100            # number of points in the y direction
nz = 100            # number of points in the z direction

x_lin   = torch.linspace( 0, L, nx , device=device)
y_lin   = torch.linspace( 0, L, ny , device=device)
z_lin   = torch.linspace( 0, L, nz , device=device)
xx, yy, zz  = torch.meshgrid( x_lin, y_lin, z_lin, indexing = "ij")

points = torch.stack([
    xx.reshape(-1),
    yy.reshape(-1),
    zz.reshape(-1)],
    axis=1).to(device)



nb_modes    = 600

#DIT
u_rms       = torch.tensor(0.222, device=device)
Lt          = torch.tensor(0.024, device=device)
kt          = 1.5*(u_rms**2) #because we suppose the flow isotropic
visc        = torch.tensor(1.8e-5, device=device)
max_l_scale = 1.0
min_l_scale = 0.01
kappa_min   = 2 * torch.pi / max_l_scale
kappa_max   = 2 * torch.pi / min_l_scale

C_G         = 2.0
dmax = torch.max(torch.tensor([L/nx, L/ny, L/nz], device=device))


epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)


output = model()

output = output.reshape( ( nx, ny, nz, 3 ) )

us_x    = output[ ..., 0 ]
us_y    = output[ ..., 1 ]
us_z    = output[ ..., 2 ]

#Velocity increments
us_x_mean   = us_x.mean()
us_y_mean   = us_y.mean()
us_z_mean   = us_z.mean()
print(f"Velocity mean computation (expected value : 0.)")
print(f"Mean(us_x)={us_x_mean}")
print(f"Mean(us_y)={us_y_mean}")
print(f"Mean(us_z)={us_z_mean}")

us_x_rms    = torch.sqrt((us_x**2).mean())
us_y_rms    = torch.sqrt((us_y**2).mean())
us_z_rms    = torch.sqrt((us_z**2).mean())
print(f"\nRMS computation (expected value : {u_rms})")
print(f"RMS(us_x)={us_x_rms}")
print(f"RMS(us_y)={us_y_rms}")
print(f"RMS(us_z)={us_z_rms}")

incr_list, long_list, trans_list = sv.velocity_increments(
us_x,
us_y,
us_z,
(dmax, dmax, dmax),
r_start = 0,
r_end   = L,
r_steps = nx)

incr_value = incr_list[2]

long_increments = long_list[incr_value]
long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

trans_increments = trans_list[incr_value]
trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)


data = long_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    long_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Longitudinal velocity increments for r ={incr_value}" )
plt.savefig("DoubleBoxLength4.1.png")
plt.show()


data = trans_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    trans_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Transverse velocity increments for r ={incr_value}" )
plt.savefig("DoubleBoxLength4.2.png")
plt.show()


torch.cuda.empty_cache()


# =============================================================================
# Turbulence parameters (Double box size & double kinetic energy)
# =============================================================================


L  = 2*torch.pi/6      # length of the periodic box
nx = 100            # number of points in the x direction
ny = 100            # number of points in the y direction
nz = 100            # number of points in the z direction

x_lin   = torch.linspace( 0, L, nx , device=device)
y_lin   = torch.linspace( 0, L, ny , device=device)
z_lin   = torch.linspace( 0, L, nz , device=device)
xx, yy, zz  = torch.meshgrid( x_lin, y_lin, z_lin, indexing = "ij")

points = torch.stack([
    xx.reshape(-1),
    yy.reshape(-1),
    zz.reshape(-1)],
    axis=1).to(device)



nb_modes    = 600

#DIT
u_rms       = 0.222 * torch.sqrt(torch.tensor(2.0, device=device))
Lt          = torch.tensor(0.024, device=device)
kt          = 1.5*(u_rms**2) #because we suppose the flow isotropic
visc        = torch.tensor(1.8e-5, device=device)
max_l_scale = 1.0
min_l_scale = 0.01
kappa_min   = 2 * torch.pi / max_l_scale
kappa_max   = 2 * torch.pi / min_l_scale

C_G         = 2.0
dmax = torch.max(torch.tensor([L/nx, L/ny, L/nz], device=device))


epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)



output = model()

output = output.reshape( ( nx, ny, nz, 3 ) )

us_x    = output[ ..., 0 ]
us_y    = output[ ..., 1 ]
us_z    = output[ ..., 2 ]

#Velocity increments
us_x_mean   = us_x.mean()
us_y_mean   = us_y.mean()
us_z_mean   = us_z.mean()
print(f"Velocity mean computation (expected value : 0.)")
print(f"Mean(us_x)={us_x_mean}")
print(f"Mean(us_y)={us_y_mean}")
print(f"Mean(us_z)={us_z_mean}")

us_x_rms    = torch.sqrt((us_x**2).mean())
us_y_rms    = torch.sqrt((us_y**2).mean())
us_z_rms    = torch.sqrt((us_z**2).mean())
print(f"\nRMS computation (expected value : {u_rms})")
print(f"RMS(us_x)={us_x_rms}")
print(f"RMS(us_y)={us_y_rms}")
print(f"RMS(us_z)={us_z_rms}")

incr_list, long_list, trans_list = sv.velocity_increments(
us_x,
us_y,
us_z,
(dmax, dmax, dmax),
r_start = 0,
r_end   = L,
r_steps = nx)

incr_value = incr_list[2]

long_increments = long_list[incr_value]
long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

trans_increments = trans_list[incr_value]
trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)


data = long_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    long_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Longitudinal velocity increments for r ={incr_value}" )
plt.savefig("DoubleKineticBox4.1.png")
plt.show()


data = trans_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    trans_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Transverse velocity increments for r ={incr_value}" )
plt.savefig("DoubleKineticBox4.2.png")
plt.show()

torch.cuda.empty_cache()
"""
# =============================================================================
# Turbulence parameters (Quadruple kinetic energy)
# =============================================================================


L  = torch.pi/6      # length of the periodic box
nx = 100            # number of points in the x direction
ny = 100            # number of points in the y direction
nz = 100            # number of points in the z direction

x_lin   = torch.linspace( 0, L, nx , device=device)
y_lin   = torch.linspace( 0, L, ny , device=device)
z_lin   = torch.linspace( 0, L, nz , device=device)
xx, yy, zz  = torch.meshgrid( x_lin, y_lin, z_lin, indexing = "ij")

points = torch.stack([
    xx.reshape(-1),
    yy.reshape(-1),
    zz.reshape(-1)],
    axis=1).to(device)



nb_modes    = 600

#DIT
u_rms       = 0.222 * torch.sqrt(torch.tensor(4.0, device=device))
Lt          = torch.tensor(0.024, device=device)
kt          = 1.5*(u_rms**2) #because we suppose the flow isotropic
visc        = torch.tensor(1.8e-5, device=device)
max_l_scale = 1.0
min_l_scale = 0.01
kappa_min   = 2 * torch.pi / max_l_scale
kappa_max   = 2 * torch.pi / min_l_scale

C_G         = 2.0
dmax = torch.max(torch.tensor([L/nx, L/ny, L/nz], device=device))


epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)

output = model()

output = output.reshape( ( nx, ny, nz, 3 ) )

us_x    = output[ ..., 0 ]
us_y    = output[ ..., 1 ]
us_z    = output[ ..., 2 ]

#Velocity increments
us_x_mean   = us_x.mean()
us_y_mean   = us_y.mean()
us_z_mean   = us_z.mean()
print(f"Velocity mean computation (expected value : 0.)")
print(f"Mean(us_x)={us_x_mean}")
print(f"Mean(us_y)={us_y_mean}")
print(f"Mean(us_z)={us_z_mean}")

us_x_rms    = torch.sqrt((us_x**2).mean())
us_y_rms    = torch.sqrt((us_y**2).mean())
us_z_rms    = torch.sqrt((us_z**2).mean())
print(f"\nRMS computation (expected value : {u_rms})")
print(f"RMS(us_x)={us_x_rms}")
print(f"RMS(us_y)={us_y_rms}")
print(f"RMS(us_z)={us_z_rms}")

incr_list, long_list, trans_list = sv.velocity_increments(
us_x,
us_y,
us_z,
(dmax, dmax, dmax),
r_start = 0,
r_end   = L,
r_steps = nx)

incr_value = incr_list[2]

long_increments = long_list[incr_value]
long_increments = (long_increments - torch.mean(long_increments)) / torch.std(long_increments)

trans_increments = trans_list[incr_value]
trans_increments = (trans_increments - torch.mean(trans_increments)) / torch.std(trans_increments)

data = long_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    long_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Longitudinal velocity increments for r ={incr_value}" )
plt.savefig("QuadrupleKinetic4.1.png")
plt.show()


data = trans_increments.cpu().detach().cpu().numpy()

x_vals = np.linspace(-5, 5, 1000)
gaussian_pdf = norm.pdf(x_vals, loc=0, scale=1)

plt.figure()
plt.hist(
    trans_increments.cpu().detach().numpy(),
    bins=100,
    density=True)
plt.plot(x_vals, gaussian_pdf, 'r--', label='Gaussian')
plt.ylabel("pdf")
plt.yscale("log")
plt.title( f"Transverse velocity increments for r ={incr_value}" )
plt.savefig("QuadrupleKinetic4.2.png")
plt.show()

