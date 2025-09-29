import SyntheticVelocityGPU as sv
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.special as spe
import numpy as np
from scipy.stats import norm
import meshio



torch.cuda.empty_cache()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

kt = torch.tensor(kt, dtype=torch.float32, device=device)
Lt = torch.tensor(Lt, dtype=torch.float32, device=device)

epsilon = torch.pow(kt, 1.5) / Lt
kappa_kol = torch.pow(epsilon / (visc**3), 0.25)


taylormicro = torch.sqrt(15.0 * visc * (u_rms**2) / epsilon)
taylormicroprime = torch.sqrt(10*visc*(epsilon/kt))

kappa_cut = 2 * torch.pi / (C_G * dmax)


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


model = MyModel(nb_modes)
model.load_state_dict(torch.load("learned_angles.pth", map_location=device))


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
plt.savefig("ExVelIncrAngles4.1.png")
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
plt.savefig("ExVelIncrAngles4.2.png")
plt.show()

