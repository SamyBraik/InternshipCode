#!/usr/bin/env python
# coding: utf-8

import SyntheticVelocityGPU as sv
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.special as spe
import numpy as np
from scipy.stats import norm
import meshio
import numpy as np


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Mesh
# =============================================================================
L  = torch.pi/6      # length of the periodic box
nx = 100           # number of points in the x direction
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



# =============================================================================
# Turbulence parameters
# =============================================================================
nb_modes    = 1000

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



# =============================================================================
# Model
# =============================================================================

class MyModel(nn.Module):
    def __init__(self, nb_modes, hidden_dim=64):
        super().__init__()
        self.nb_modes = nb_modes
        self.embedding = nn.Embedding(nb_modes, hidden_dim)  
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim+3, 1003),
            nn.ReLU(),
            nn.Linear(1003,1280),
            nn.ReLU(),
            nn.Linear(1280,2540),
            nn.ReLU(),
            nn.Linear(2540,1280),
            nn.ReLU(),   
            nn.Linear(1280, 1003),
            nn.ReLU(),
            nn.Linear(1003, 3) 
        )
        
    def forward(self, points,u_rms,Lt,visc):
        device = points.device
        idx = torch.arange(self.embedding.num_embeddings, device=device)  
        
        h = self.embedding(idx)  

        glob = torch.stack([u_rms,Lt,visc]).to(device)
        glob = glob.unsqueeze(0).repeat(self.nb_modes,1)

        x = torch.cat([h,glob],dim=1)

        params = self.mlp(x)                     
        
        phi   = torch.pi * torch.sigmoid(params[:, 0:1])
        theta = torch.pi * torch.sigmoid(params[:, 1:2])
        alpha = 2 * torch.pi * torch.sigmoid(params[:, 2:3])
        psi   = torch.distributions.Uniform(0., 2*torch.pi).sample((self.nb_modes,1)).to(device)
        
        cos_phi, sin_phi = torch.cos(phi), torch.sin(phi)
        cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
        cos_alpha, sin_alpha = torch.cos(alpha), torch.sin(alpha)

        sigma1 = cos_phi * cos_theta * cos_alpha - sin_phi * sin_alpha
        sigma2 = sin_phi * cos_theta * cos_alpha + cos_phi * sin_alpha
        sigma3 = -sin_theta * cos_alpha
        sigma = torch.stack([sigma1, sigma2, sigma3], dim=1)
        sigma = sigma.squeeze(-1)

        kappa1 = sin_theta * cos_phi
        kappa2 = sin_theta * sin_phi
        kappa3 = cos_theta
        kappa = torch.stack([kappa1, kappa2, kappa3], dim=1)
        kappa = kappa.squeeze(-1)

        output = sv.synthetic_velocity(
            points, self.embedding.num_embeddings, C_G, dmax,
            kappa_min, kappa_max, kt, Lt, psi, kappa, sigma, visc
        )

        return output



 
# =============================================================================
# Losses
# =============================================================================        

  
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
        


# =============================================================================
# Training
# =============================================================================

model = MyModel(nb_modes).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,          
    patience=150,         
    threshold=1e-3,         
    min_lr=1e-6,           
    cooldown=10        
)



loss_history = []
flat_long_history = []
flat_trans_history = []
spec_loss_history = []

for epoch in range(5001):
    optimizer.zero_grad()

    output = model(points,u_rms,Lt,visc)

    output = output.reshape( ( nx, ny, nz, 3 ) )

    normalized_output = torch.zeros_like(output)

    for i in range(3):
        comp = output[..., i]
        current_rms = torch.sqrt((comp**2).mean())
        normalized_output[..., i] = comp / (current_rms + 1e-8) * 0.222 

        us_x    = normalized_output[ ..., 0].to(device)
        us_y    = normalized_output[ ..., 1 ].to(device)
        us_z    = normalized_output[ ..., 2 ].to(device)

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
         + 1e3* torch.nn.functional.mse_loss((us_y**2).mean(), torch.tensor(0.222**2,device=device)) \
         + 1e3* torch.nn.functional.mse_loss((us_z**2).mean(), torch.tensor(0.222**2,device=device)) \
         + 1e3* torch.nn.functional.mse_loss((us_x**2).mean(), torch.tensor(0.222**2,device=device))


    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
    optimizer.step()

    loss_history.append(loss.item())
    flat_long_history.append(flat_long.item())
    flat_trans_history.append(flat_trans.item())
    spec_loss_history.append(1e3*spec_loss.item())

    scheduler.step(loss.item())


    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]['lr']:.2e}")




torch.save(model.state_dict(),"NN_model.pth")

plt.figure(figsize=(8, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss principale")
plt.grid(True)
plt.tight_layout()
plt.show()




plt.figure(figsize=(8, 4))
plt.plot(flat_long_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss longitudinal")
plt.grid(True)
plt.tight_layout()
plt.show()




plt.figure(figsize=(8, 4))
plt.plot(flat_trans_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss transverse")
plt.grid(True)
plt.tight_layout()
plt.show()




plt.figure(figsize=(8, 4))
plt.plot(spec_loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss spectre")
plt.grid(True)
plt.tight_layout()
plt.show()


# =============================================================================
# Velocity increments
# =============================================================================


#Output from the learned angles
output = model(points,u_rms,Lt,visc)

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

key = min(long_list.keys())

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
plt.savefig("VelIncr4.1.png")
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
plt.savefig("VelIncr4.2.png")
plt.show()




# =============================================================================
# Energy spectrum comparison
# =============================================================================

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

