import numpy as np
from scipy import special
from tqdm import tqdm

from hcipy import *

'''
Most of this module was adapted from a git repo I found online. I unfortunately cannot find the original module, but this code is not mine. I have made some modifications to it, but most of it is the same as the original. Down the line if gpi2_ao_sims is made public we will need to track down the original source and give proper credit.
'''

def R_nm_Jacobi(n, m, rho):
    '''
    Computes the Radial Zernike polynomial R_nm using a faster Jacobi-based method.
    
    The relationship is:
        R_nm(rho) = (-1)^[(n-m)/2] * rho^|m| * J_{[(n-m)/2]}^{|m|, 0}(1 - 2 * rho^2)

    Parameters
    ----------
    n : int
        Zernike radial order.
    m : int
        Zernike azimuthal order.
    rho : np.ndarray
        Radial coordinate, normalized to [0, 1].

    Returns
    -------
    np.ndarray
        Evaluated radial Zernike polynomial.
    '''
    n, m = np.abs(n), np.abs(m)
    m_m = (n - m) // 2
    x = 1.0 - 2 * rho ** 2
    return (-1) ** m_m * rho ** m * Jacobi(x, n=m_m, alfa=m, beta=0)


def Jacobi(x, n, alfa, beta):
    '''
    Evaluates the Jacobi polynomial J_{n}^{alfa, beta}(x) using a 3-term recurrence relation.

    Parameters
    ----------
    x : np.ndarray
        Evaluation points in the range [-1, 1].
    n : int
        Order of the Jacobi polynomial.
    alfa : int
        Alpha parameter for the Jacobi polynomial.
    beta : int
        Beta parameter for the Jacobi polynomial.

    Returns
    -------
    np.ndarray
        Evaluated Jacobi polynomial.
    '''
    J0 = np.ones_like(x)
    J1 = 0.5 * ((alfa - beta) + (alfa + beta + 2) * x)

    if n == 0:
        return J0
    elif n == 1:
        return J1

    J2 = None
    alfa_beta = alfa + beta
    for n_n in range(2, n + 1):
        n2_alfa_beta = 2 * n_n + alfa_beta
        a1n = 2 * n_n * (n_n + alfa_beta) * (n2_alfa_beta - 2)
        a2n = (n2_alfa_beta - 1) * (x * n2_alfa_beta * (n2_alfa_beta - 2) + alfa ** 2 - beta ** 2)
        a3n = 2 * (n_n + alfa - 1) * (n_n + beta - 1) * n2_alfa_beta

        J2 = (a2n * J1 - a3n * J0) / a1n
        J0, J1 = J1, J2  # Shift polynomials for next iteration

    return J2


def Z_nm(n, m, rho, theta, normalize_noll=True, mode='Jacobi'):
    '''
    Evaluates a Zernike polynomial Z_nm of given order using different methods.

    Parameters
    ----------
    n : int
        Radial order of the Zernike polynomial.
    m : int
        Azimuthal order of the Zernike polynomial.
    rho : np.ndarray
        Radial coordinate, normalized to [0, 1].
    theta : np.ndarray
        Azimuthal coordinate in radians.
    normalize_noll : bool, optional
        If True, applies Noll normalization. Default is True.
    mode : str, optional
        Calculation mode ('Standard', 'Jacobi', 'ChongKintner'). Default is 'Jacobi'.

    Returns
    -------
    np.ndarray
        Evaluated Zernike polynomial.
    '''

    R = R_nm_Jacobi(n, m, rho)

    if m == 0:
        norm_coeff = np.sqrt(n + 1) if normalize_noll else 1.0
        return norm_coeff * R
    elif m > 0:
        norm_coeff = np.sqrt(2) * np.sqrt(n + 1) if normalize_noll else 1.0
        return norm_coeff * R * np.cos(np.abs(m) * theta)
    else:  # m < 0
        norm_coeff = np.sqrt(2) * np.sqrt(n + 1) if normalize_noll else 1.0
        return norm_coeff * R * np.sin(np.abs(m) * theta)


def zernIndex(j):
    '''
    Find the [n,m] list giving the radial order n and azimuthal order
    of the Zernike polynomial of Noll index j.
    Parameters:
        j (int): The Noll index for Zernike polynomials
    Returns:
        list: n, m values
    '''
    n = int((-1.+np.sqrt(8*(j-1)+1))/2.)
    p = (j-(n*(n+1))/2.)
    k = n%2
    m = int((p+k)/2.)*2 - k

    if m!=0:
        if j%2==0:
            s=1
        else:
            s=-1
        m *= s

    return [n, m]

def _even(x):
    return x%2 == 0

def _zernike_parity( j, jp):
    return _even(j-jp)

def make_kl_basis(pupil_grid, npix_image, n_modes_max, primary_diameter, secondary_diameter, first_noll=1, overfill=1.0):
    '''
    Precalculate KL modes by diagonalizing the Kolmogorov covariance matrix.

    - The first mode (aperture) is skipped.
    - The second and third modes (first and second returned) are tip-tilt.
    - The rest are KL modes from the diagonalization of the Kolmogorov matrix.

    Parameters
    ----------
    npix_image : int
        Number of pixels in the pupil plane (used for mode generation).
    n_modes_max : int
        Maximum number of KL modes to compute.
    first_noll : int
        First Noll index to consider (j=1 is aperture, j=2/3 are tip/tilt).
    overfill : float
        Controls scaling of the pupil (optional, defaults to 1.0).

    Returns
    -------
    np.ndarray
        3D array of KL modes with shape (n_modes, npix_image, npix_image).
    '''

    # Adjust Noll indexing to match Python's 0-based indexing
    first_noll -= 1  
    n_modes_max += first_noll  # Adjust for the full set of modes to compute

    obstructed_aperture = make_obstructed_circular_aperture(primary_diameter, secondary_diameter/primary_diameter)(pupil_grid)

    print("Computing Kolmogorov covariance matrix...")
    # Initialize the covariance matrix
    covariance = np.zeros((n_modes_max, n_modes_max))

    # Compute the Kolmogorov covariance matrix
    for j in range(n_modes_max):
        n, m = zernIndex(j + 1)  # Get Zernike indices for mode j

        for jpr in range(n_modes_max):
            npr, mpr = zernIndex(jpr + 1)  # Zernike indices for mode j'

            # Check if the modes are of the same type and obey parity
            delta_z = (m == mpr) and (_zernike_parity(j, jpr) or m == 0)

            if delta_z:
                # Calculate the phase factor and coefficients
                phase = (-1.0) ** (0.5 * (n + npr - 2 * m))
                t1 = np.sqrt((n + 1) * (npr + 1))
                t2 = (
                    special.gamma(14 / 3.0) * special.gamma(11 / 6.0) ** 2
                    * (24 / 5.0 * special.gamma(6 / 5.0)) ** (5 / 6.0)
                    / (2.0 * np.pi ** 2)
                )

                # Compute the covariance term Kzz
                Kzz = t2 * t1 * phase
                t1 = special.gamma(0.5 * (n + npr - 5 / 3.0))
                t2 = (
                    special.gamma(0.5 * (n - npr + 17 / 3.0))
                    * special.gamma(0.5 * (npr - n + 17 / 3.0))
                    * special.gamma(0.5 * (n + npr + 23 / 3.0))
                )
                covariance[j, jpr] = Kzz * t1 / t2

    # Set the first row and column to 0 (skip aperture mode)
    covariance[0, :] = 0.0
    covariance[:, 0] = 0.0
    covariance[0, 0] = 1.0

    print("Diagonalizing the Kolmogorov covariance matrix...")
    # Perform Singular Value Decomposition (SVD)
    u, s, vh = np.linalg.svd(covariance)
    vh[np.abs(vh) < 1e-10] = 0.0  # Set small values to 0 for numerical stability

    print("Computing KL modes...")
    # Set up coordinates for generating KL modes
    x = np.linspace(-1, 1, npix_image)
    xx, yy = np.meshgrid(x, x)
    rho = overfill * np.sqrt(xx ** 2 + yy ** 2)  # Radial coordinates
    theta = np.arctan2(yy, xx)  # Angular coordinates
    #aperture_mask = rho <= 1.0  # Define the aperture mask

    # Initialize the KL modes array
    KL_modes = []
    noll_Z = 1 + np.arange(n_modes_max)  # Noll indices for the modes

    # Loop through each KL mode
    for mode in tqdm(range(n_modes_max), desc="Generating KL Modes"):
        kl_mode = np.zeros((npix_image, npix_image))
        cz = vh[mode, :]  # Coefficients for the current mode
        non_zero_indices = np.where(cz != 0)[0]  # Find non-zero coefficients

        # Sum the contributions from relevant Zernike modes
        for i in range(len(non_zero_indices)):
            jz = noll_Z[non_zero_indices[i]]  # Noll index for the mode
            coeff = cz[non_zero_indices[i]]  # Coefficient value
            n, m = zernIndex(jz)  # Get Zernike indices
            Z = Z_nm(n, m, rho, theta, normalize_noll=True, mode='Jacobi')
            kl_mode += coeff * Z # Add contribution
            kl_field = Field(kl_mode.ravel(), pupil_grid) * obstructed_aperture
        KL_modes.append(kl_field)

    # Skip the aperture mode and return the result
    #KL_modes = KL_modes[first_noll + 1 :, :, :]

    return KL_modes[first_noll:]