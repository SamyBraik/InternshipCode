import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)

def synthetic_velocity(
        x           : torch.Tensor, 
        nb_modes    : int ,
        C_G         : float ,
        dmax        : float ,
        kappa_min   : float ,
        kappa_max   : float ,
        kt          : float ,
        Lt          : float ,
        random_psi  : torch.Tensor ,
        random_kappa: torch.Tensor ,
        random_sigma: torch.Tensor ,
        visc        : float) -> torch.Tensor :
    
    device = x.device  

    kt = kt.to(device)
    Lt = Lt.to(device)
    visc = visc.to(device)
    C_G = torch.tensor(C_G, device=device)
    dmax = dmax.to(device)
    kappa_min = torch.tensor(kappa_min, device=device)
    kappa_max = torch.tensor(kappa_max, device=device)

    kappa_cut = cut_off_wave_number(C_G, dmax, device)
    epsilon = torch.pow(kt, 1.5) / Lt
    kappa_kol = torch.pow(epsilon / visc / visc / visc, 0.25)

    n   = torch.arange(nb_modes, device=device)

    kn  = wave_number(n, nb_modes, kappa_min, kappa_max, "linear")
    knp = wave_number(n+1, nb_modes, kappa_min, kappa_max, "linear")

    kn = kn.to(device)
    knp = knp.to(device)
    
    mask = (kn < kappa_cut).to(device)
    
    kn_masked               = kn[mask]
    knp_masked              = knp[mask]
    random_psi_masked       = random_psi[mask]
    random_kappa_masked     = random_kappa[mask]  
    random_sigma_masked     = random_sigma[mask] 
      
    En  = energy_spectrum(kn_masked, kt, Lt, kappa_kol, device=device)
    un  = torch.sqrt(En * (knp_masked - kn_masked))
    
    x_dot_wave = torch.mm(x, random_kappa_masked.T)
    arg = random_psi_masked.view(1, -1) + kn_masked.view(1, -1) * x_dot_wave
    
    mode = 2 * un * torch.cos(arg)
    result = torch.mm(mode, random_sigma_masked)

    return result


def initialize_coefficients(nb_modes: int, device=None) -> tuple:
    if device is None:
        device = torch.device("cpu")

    random_psi = torch.rand(nb_modes, device=device) * 2 * torch.pi

    phi = torch.arccos(1 - 2 * torch.rand(nb_modes, device=device))
    theta = torch.rand(nb_modes, device=device) * 2 * torch.pi
    alpha = torch.rand(nb_modes, device=device) * 2 * torch.pi

    cos_phi, sin_phi = torch.cos(phi), torch.sin(phi)
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    cos_alpha, sin_alpha = torch.cos(alpha), torch.sin(alpha)

    random_kappa = torch.stack([
        sin_theta * cos_phi,
        sin_theta * sin_phi,
        cos_theta
    ], dim=1)

    random_sigma = torch.stack([
        cos_phi * cos_theta * cos_alpha - sin_phi * sin_alpha,
        sin_phi * cos_theta * cos_alpha + cos_phi * sin_alpha,
        -sin_theta * cos_alpha
    ], dim=1)

    return random_psi, random_kappa, random_sigma


def cut_off_wave_number(C_G: float, dmax: float, device=None):
    return (2 * torch.pi / (C_G * dmax)).to(device)


def wave_number(n: torch.Tensor,
                nb_modes: int,
                kappa_min: float,
                kappa_max: float,
                fourier_disc: str,
                device=None) -> torch.Tensor:
    if fourier_disc == "linear":
        dk = (kappa_max - kappa_min) / (nb_modes - 1)
        result = kappa_min + n * dk
    else:
        result = kappa_min * torch.pow(kappa_max / kappa_min,
                                       n / (nb_modes - 1))
    return result.to(device)


def energy_spectrum(kappa: torch.Tensor,
                    kt: torch.Tensor,
                    Lt: torch.Tensor,
                    kappa_kol: torch.Tensor,
                    spectrum: str = "von_Karman_Pao",
                    device=None) -> torch.Tensor:

    match spectrum:
        case "von_Karman_Chaouat":
            ALPHA_E = 1.
            ALPHA_L = 0.804078
            kappa_e = 1. / (ALPHA_L * Lt)
            xx = ALPHA_E * kt / 1.5
            yy = kappa / kappa_e
            result = (xx / kappa_e) * yy**2 / (1. + yy**3)**(11./9.)
        case "von_Karman_Pao":
            ALPHA_E = 1.45276
            ALPHA_L = 1.33899
            kappa_e = 1. / (ALPHA_L * Lt)
            xx = ALPHA_E * kt / 1.5
            yy = (kappa / kappa_e)**2
            result = (xx / kappa_e) * yy**2 / (1. + yy)**(17./6.)
            result *= torch.exp(-2. * (kappa / kappa_kol)**2)
        case "Passot_Pouquet":
            ALPHA_E = 32. * torch.sqrt(2. / torch.pi) / 3.
            ALPHA_L = 1. / torch.sqrt(2.*torch.pi)
            kappa_e = 1. / (ALPHA_L * Lt)
            xx = ALPHA_E * kt
            yy = (kappa / kappa_e)**2
            result = (xx / kappa_e) * yy**2 * torch.exp(-2.*yy)
        case _:
            raise ValueError(f"spectrum {spectrum} not recognized")
    return result.to(device)

def compute_tke_spectrum(
        u   : torch.Tensor,
        v   : torch.Tensor,
        w   : torch.Tensor,
        l   : float,
        n   : int) -> tuple:
    

    device = u.device

    def movingaverage(interval: torch.Tensor, window_size: int) -> torch.Tensor:
        kernel = torch.ones(1, 1, window_size, device=interval.device, dtype=interval.dtype) / window_size
        padding = (window_size - 1) // 2
        interval = interval.unsqueeze(0).unsqueeze(0)  # (N) -> (1,1,N)
        padded = F.pad(interval, (padding, padding), mode="constant", value=0)
        result = F.conv1d(padded, kernel, padding=0)
        return result.squeeze(0).squeeze(0)

    nx = ny = nz = n
    nt = nx * ny * nz

    uf = torch.fft.fftn(u, dim=(-3, -2, -1)) / nt
    vf = torch.fft.fftn(v, dim=(-3, -2, -1)) / nt
    wf = torch.fft.fftn(w, dim=(-3, -2, -1)) / nt
    
    tkef = 0.5 * (uf.abs().square() + vf.abs().square() + wf.abs().square()).real

    k0 = 2 * torch.pi / l
    knorm = k0 

    wave_numbers = knorm * torch.arange(0, n, device=device)

    kx = torch.arange(nx, device=device)
    ky = torch.arange(ny, device=device)
    kz = torch.arange(nz, device=device)
    
    kx = torch.where(kx > nx/2, kx - nx, kx)
    ky = torch.where(ky > ny/2, ky - ny, ky)
    kz = torch.where(kz > nz/2, kz - nz, kz)
    
    Kx, Ky, Kz = torch.meshgrid(kx, ky, kz, indexing='ij')
    Rk = torch.sqrt(Kx**2 + Ky**2 + Kz**2)
    k_bin = Rk.long()
    
    tke_spectrum = torch.zeros(n, device=device)
    valid_mask = (k_bin < n)
    k_bin_flat = k_bin[valid_mask].flatten()
    tkef_flat = tkef[valid_mask].flatten()
    
    if len(k_bin_flat) > 0:
        tke_spectrum.scatter_add_(0, k_bin_flat, tkef_flat)
    
    tke_spectrum = tke_spectrum / knorm
    tkespecsmooth = movingaverage(tke_spectrum, 3)
    
    knyquist = knorm * min(nx, ny, nz) / 2
    return wave_numbers, tke_spectrum, tkespecsmooth, knyquist



def velocity_increments(
        u_x     : torch.Tensor , 
        u_y     : torch.Tensor , 
        u_z     : torch.Tensor ,  
        spacing : tuple, 
        r_start : float, 
        r_end   : float, 
        r_steps : int):
    """
    Compute longitudinal and transverse velocity increments for 3D vector field.
    """

    device = u_x.device

    u = torch.stack((u_x, u_y, u_z), axis=-1)  # shape (nx, ny, nz, 3)
    nx, ny, nz = u.shape[0:3]
    
    long_incr  = {}
    trans_incr = {}

    incr_list = torch.linspace(r_start, r_end, r_steps, device=device)
    
    for incr in incr_list:
        key             = float(incr.item())  
        long_incr_list  = []
        trans_incr_list = []

        
        for i in range(3):
            incr_steps = int(round((incr / spacing[i]).item()))
            
            if incr_steps > 0:                                
            
                if i == 0:
                    u_shifted = u[incr_steps:, :, :]
                    u_current = u[:-incr_steps, :, :]
                elif i == 1:
                    u_shifted = u[:, incr_steps:, :]
                    u_current = u[:, :-incr_steps, :]
                else:
                    u_shifted = u[:, :, incr_steps:]
                    u_current = u[:, :, :-incr_steps]
                
                d_r_u = u_shifted - u_current
                
                long_incr_list.append(d_r_u[..., i].flatten())
                
                for j in range(3):
                    if j != i:
                        trans_incr_list.append(d_r_u[..., j].flatten())
                
        long_incr[key]  = torch.cat(long_incr_list)  if long_incr_list  else torch.tensor([], device=device)
        trans_incr[key] = torch.cat(trans_incr_list) if trans_incr_list else torch.tensor([], device=device)

    return incr_list.cpu().numpy(), long_incr, trans_incr
