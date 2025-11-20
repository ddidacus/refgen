import numpy as np
import math
from scipy.integrate import quad
import warnings
import CoolProp.CoolProp as CP
import traceback # Added for better error reporting

# --- Constants ---
R_GAS = 8.314462618  # Universal gas constant in J/(mol·K)

# --- Ideal Gas Calculation Functions (using NASA polynomial structure) ---

def calculate_cp_from_coeffs(T: float, coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                           Tmin: float, Tmid: float, Tmax: float, Cp0: float, CpInf: float) -> float:
    """
    Calculate ideal gas heat capacity (Cp^ig) from NASA polynomial coefficients at temperature T.
    Args:
        T: Temperature (K)
        coeffs_low: Coefficients for the low-temperature range [a1, a2, a3, a4, a5, a6, a7]
        coeffs_high: Coefficients for the high-temperature range [a1, a2, a3, a4, a5, a6, a7]
        Tmin: Minimum temperature for the polynomial set (K)
        Tmid: Midpoint temperature separating low/high ranges (K)
        Tmax: Maximum temperature for the polynomial set (K)
        Cp0: Heat capacity at 0 K (often theoretical, J/mol·K) - Not used here
        CpInf: Heat capacity at infinite T (often theoretical, J/mol·K) - Not used here

    Returns:
        Ideal gas heat capacity Cp^ig (J/mol·K)
    """
    if not (Tmin <= T <= Tmax):
        # Only warn if T is significantly outside the range to avoid boundary warnings
        if not np.isclose(T, Tmin, atol=1e-6) and not np.isclose(T, Tmax, atol=1e-6):
             warnings.warn(f"Temperature T={T:.2f}K is outside the valid range [{Tmin:.1f}K, {Tmax:.1f}K] for the NASA polynomial.",
                      stacklevel=2)
        # Decide on behavior: extrapolate (as done here implicitly) or raise error/return NaN
        # Be cautious about extrapolation accuracy.

    # Select the correct set of coefficients based on temperature T and midpoint Tmid
    coeffs = coeffs_low if T <= Tmid else coeffs_high
    a1, a2, a3, a4, a5, a6, a7 = coeffs # a6, a7 are for H and S calculation, not Cp

    # Calculate Cp/R using the NASA polynomial form
    # Cp/R = a1 + a2*T + a3*T^2 + a4*T^3 + a5*T^4
    cp_over_R = a1 + a2*T + a3*T**2 + a4*T**3 + a5*T**4
    # Return Cp in J/mol·K
    return cp_over_R * R_GAS

def calculate_hig(T: float, T_ref: float, h_ref: float,
                  coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                  Tmin: float, Tmid: float, Tmax: float, Cp0: float, CpInf: float) -> float:
    """
    Calculate ideal gas enthalpy h^ig(T) relative to a reference state (T_ref, h_ref).
    h^ig(T) = h_ref + integral(Cp^ig(T') dT') from T_ref to T
    Args:
        T: Target temperature (K)
        T_ref: Reference temperature (K)
        h_ref: Reference enthalpy (J/mol)
        coeffs_low, coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf: NASA polynomial parameters.

    Returns:
        Ideal gas enthalpy h^ig (J/mol)
    """
    # Define the integrand function Cp^ig(T') using the previously defined function
    integrand = lambda T_prime: calculate_cp_from_coeffs(
        T_prime, coeffs_low, coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf
    )

    # Perform numerical integration using scipy.integrate.quad
    # Handle potential crossing of Tmid within the integration interval
    if (T_ref < Tmid < T) or (T < Tmid < T_ref):
        # If Tmid is within the interval [T_ref, T], specify it as a point for quad
        # This helps improve accuracy when the function definition changes at Tmid
        integral_val, integral_err = quad(integrand, T_ref, T, points=[Tmid], epsabs=1e-7, epsrel=1e-7)
    else:
        # If Tmid is outside the interval, integrate directly
        integral_val, integral_err = quad(integrand, T_ref, T, epsabs=1e-7, epsrel=1e-7)


    # Check for significant integration error reported by quad
    # Check absolute error if integral_val is near zero
    rel_err = abs(integral_err / integral_val) if integral_val != 0 else np.inf
    if integral_val == 0 and abs(integral_err) > 1e-3: # Check absolute error if result is zero
         warnings.warn(f"Potential high absolute error ({integral_err:.2e}) in h^ig integration (result is zero).", stacklevel=2)
    elif integral_val != 0 and rel_err > 0.01: # Check relative error otherwise
         warnings.warn(f"High relative error ({rel_err:.2e}) in h^ig integration.", stacklevel=2)

    # Return the calculated enthalpy: reference enthalpy + integrated change
    return h_ref + integral_val

def calculate_sig(T: float, P: float, T_ref: float, P_ref: float, s_ref: float,
                  coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                  Tmin: float, Tmid: float, Tmax: float, Cp0: float, CpInf: float) -> float:
    """
    Calculate ideal gas entropy s^ig(T, P) relative to a reference state (T_ref, P_ref, s_ref).
    s^ig(T, P) = s_ref + integral(Cp^ig(T')/T' dT') from T_ref to T - R * ln(P / P_ref)
    Args:
        T: Target temperature (K)
        P: Target pressure (Pa)
        T_ref: Reference temperature (K)
        P_ref: Reference pressure (Pa)
        s_ref: Reference entropy (J/(mol·K))
        coeffs_low, coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf: NASA polynomial parameters.

    Returns:
        Ideal gas entropy s^ig (J/(mol·K))
    """
    # Define the integrand function Cp^ig(T') / T'
    # Avoid division by zero at T'=0 if integration range includes it (though unlikely here)
    integrand = lambda T_prime: calculate_cp_from_coeffs(
        T_prime, coeffs_low, coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf
    ) / T_prime if T_prime > 0 else 0.0 # Return 0 if T_prime is 0 to avoid division error

    # Perform numerical integration using scipy.integrate.quad
    # Handle potential crossing of Tmid within the integration interval
    if (T_ref < Tmid < T) or (T < Tmid < T_ref):
        # If Tmid is within the interval [T_ref, T], specify it as a point for quad
        integral_val, integral_err = quad(integrand, T_ref, T, points=[Tmid], epsabs=1e-9, epsrel=1e-9) # Higher precision needed for entropy
    else:
        integral_val, integral_err = quad(integrand, T_ref, T, epsabs=1e-9, epsrel=1e-9)

    # Check for significant integration error reported by quad
    rel_err = abs(integral_err / integral_val) if integral_val != 0 else np.inf
    if integral_val == 0 and abs(integral_err) > 1e-4: # Check absolute error if result is zero
         warnings.warn(f"Potential high absolute error ({integral_err:.2e}) in s^ig integration (result is zero).", stacklevel=2)
    elif integral_val != 0 and rel_err > 0.01: # Check relative error otherwise
         warnings.warn(f"High relative error ({rel_err:.2e}) in s^ig integration.", stacklevel=2)

    # Calculate the pressure correction term for ideal gas entropy
    # Ensure P and P_ref are positive before taking the logarithm
    if P <= 0 or P_ref <= 0:
        raise ValueError("Pressure must be positive for entropy calculation.")
    pressure_term = R_GAS * np.log(P / P_ref)

    # Return the calculated entropy: reference entropy + integrated change - pressure correction
    return s_ref + integral_val - pressure_term

def calculate_absolute_hig(T: float,
                           coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                           Tmid: float, Tmin: float = -np.inf, Tmax: float = np.inf) -> float:
    """
    Calculates the absolute ideal gas enthalpy H°(T) using the NASA 7-coefficient polynomial formula.
    H°(T) = R * T * (a1 + a2*T/2 + a3*T²/3 + a4*T³/4 + a5*T⁴/5 + a6/T)

    This enthalpy is relative to the constituent elements in their standard state
    at the reference temperature used for the enthalpy of formation embedded in a6.

    Args:
        T: Target temperature (K). Must be > 0.
        coeffs_low: Coefficients for the low-temperature range [a1..a7].
        coeffs_high: Coefficients for the high-temperature range [a1..a7].
        Tmid: Midpoint temperature separating low/high ranges (K).
        Tmin: Optional: Minimum temperature for polynomial validity (for warnings).
        Tmax: Optional: Maximum temperature for polynomial validity (for warnings).


    Returns:
        Absolute ideal gas enthalpy H°(T) (J/mol).
    """
    if T <= 0:
        raise ValueError("Temperature T must be positive for NASA enthalpy calculation.")

    # Optional: Warn if outside the specified polynomial range
    if not (Tmin <= T <= Tmax):
        # Avoid warnings at the exact boundaries if T equals Tmin or Tmax
        if not np.isclose(T, Tmin, atol=1e-6) and not np.isclose(T, Tmax, atol=1e-6):
             warnings.warn(f"Temperature T={T:.2f}K is outside the recommended range [{Tmin:.1f}K, {Tmax:.1f}K] for the NASA polynomial.",
                           stacklevel=2)

    # Select the correct set of coefficients based on temperature T
    coeffs = coeffs_low if T <= Tmid else coeffs_high
    a1, a2, a3, a4, a5, a6, _ = coeffs # a7 is not needed for H

    # Calculate H/(R*T) using the NASA formula
    # Handle T components carefully to avoid large intermediate numbers if possible
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    h_over_RT = (a1 + a2 * T / 2.0 + a3 * T2 / 3.0 +
                 a4 * T3 / 4.0 + a5 * T4 / 5.0 + a6 / T)

    # Return H = R * T * (H/(R*T))
    return R_GAS * T * h_over_RT

def calculate_absolute_sig(P: float, T: float, # Renamed for clarity
                                coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                                Tmid: float, Tmin: float = -np.inf, Tmax: float = np.inf,
                                P_std: float = 101325.0) -> float:
    """
    Calculates the ideal gas entropy s_ig(T, P) using the NASA 7-coefficient polynomial formula
    corrected for the actual pressure P relative to the standard pressure P_std.
    s_ig(T, P) = S°(T) - R_GAS * ln(P / P_std)
    where S°(T) / R = a1*ln(T) + a2*T + a3*T²/2 + a4*T³/3 + a5*T⁴/4 + a7

    Args:
        P : Target pressure (Pa). Must be > 0.
        T: Target temperature (K). Must be > 0.
        coeffs_low: Coefficients for the low-temperature range [a1..a7].
        coeffs_high: Coefficients for the high-temperature range [a1..a7].
        Tmid: Midpoint temperature separating low/high ranges (K).
        Tmin: Optional: Minimum temperature for polynomial validity (for warnings).
        Tmax: Optional: Maximum temperature for polynomial validity (for warnings).
        P_std: Standard pressure for NASA coefficients (Pa). Defaults to 1 atm = 101325.0 Pa.

    Returns:
        Ideal gas entropy s_ig(T, P) (J/(mol·K)).
    """
    if P <= 0:
        raise ValueError("Pressure P must be positive for entropy calculation.")
    if T <= 0:
        raise ValueError("Temperature T must be positive for NASA entropy calculation (log term).")
    if P_std <= 0:
        raise ValueError("Standard pressure P_std must be positive.")

    # Optional: Warn if outside the specified polynomial range
    if not (Tmin <= T <= Tmax):
        if not np.isclose(T, Tmin, atol=1e-6) and not np.isclose(T, Tmax, atol=1e-6):
             warnings.warn(f"Temperature T={T:.2f}K is outside the recommended range [{Tmin:.1f}K, {Tmax:.1f}K] for the NASA polynomial.",
                           stacklevel=2)

    # Select the correct set of coefficients based on temperature T
    coeffs = coeffs_low if T <= Tmid else coeffs_high
    a1, a2, a3, a4, a5, _, a7 = coeffs # a6 is not needed for S

    # Calculate S°(T)/R using the NASA formula (temperature dependent part)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    s_std_over_R = (a1 * math.log(T) + a2 * T + a3 * T2 / 2.0 +
                    a4 * T3 / 3.0 + a5 * T4 / 4.0 + a7)

    # Calculate S°(T) - the standard entropy at P_std
    s_std = R_GAS * s_std_over_R

    # Apply pressure correction: s_ig(T, P) = S°(T) - R*ln(P/P_std)
    pressure_correction_term = R_GAS * math.log(P / P_std)
    s_ig = s_std - pressure_correction_term

    return s_ig

# --- Peng-Robinson EOS and Departure Function Calculations ---

def calculate_pr_eos_params(T: float, Tc: float, Pc: float, omega: float) -> dict:
    """
    Calculate Peng-Robinson EOS parameters a(T), b, and da/dT.
    Args:
        T: Temperature (K)
        Tc: Critical Temperature (K)
        Pc: Critical Pressure (Pa)
        omega: Acentric factor

    Returns:
        Dictionary containing 'a', 'b', 'kappa', 'alpha', 'da_dT'
    """
    # Basic input validation
    if T <= 0 or Tc <= 0 or Pc <= 0:
        raise ValueError("T, Tc, and Pc must be positive.")

    # Calculate kappa based on acentric factor using the standard correlation
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega**2

    # Calculate b (co-volume parameter) using critical properties
    b = 0.07780 * R_GAS * Tc / Pc

    # Calculate a_c (attraction parameter at Tc) using critical properties
    a_c = 0.45724 * (R_GAS**2 * Tc**2) / Pc

    # Calculate alpha(T), the temperature-dependent part of 'a'
    Tr = T / Tc  # Reduced temperature
    # Prevent sqrt of negative number if T is slightly negative due to float issues
    sqrt_Tr = np.sqrt(max(0, Tr))
    alpha = (1 + kappa * (1 - sqrt_Tr))**2

    # Calculate a(T), the temperature-dependent attraction parameter
    a = a_c * alpha

    # Calculate the temperature derivative of a(T), da/dT = a_c * d(alpha)/dT
    # d(alpha)/dT = - (kappa / sqrt(T*Tc)) * (1 + kappa * (1 - sqrt(T/Tc)))
    sqrt_T_Tc = np.sqrt(T * Tc) # Calculate sqrt(T*Tc) once
    if sqrt_T_Tc == 0:
        # Handle the case where T or Tc is zero
        d_alpha_dT = 0 # Derivative is zero at T=0
        warnings.warn("sqrt(T*Tc) is zero. Setting d_alpha_dT to 0.", stacklevel=2)
    else:
        # Calculate the derivative using the formula
        d_alpha_dT = - (kappa / sqrt_T_Tc) * (1 + kappa * (1 - sqrt_Tr))
    da_dT = a_c * d_alpha_dT

    # Return calculated parameters in a dictionary
    return {'a': a, 'b': b, 'kappa': kappa, 'alpha': alpha, 'da_dT': da_dT}

def solve_pr_eos_Z(T: float, P: float, a: float, b: float) -> float:
    """
    Solves the cubic Peng-Robinson EOS for the compressibility factor Z.
    Args:
        T: Temperature (K)
        P: Pressure (Pa)
        a: PR EOS parameter a(T) (Pa·m^6/mol^2)
        b: PR EOS parameter b (m^3/mol)

    Returns:
        Compressibility factor Z (dimensionless). Selects the physically relevant root.
    """
    # Input validation
    if R_GAS <= 0 or T <=0:
        raise ValueError("Gas constant R and Temperature T must be positive.")
    if P < 0:
         raise ValueError("Pressure P cannot be negative.")

    # Calculate dimensionless groups A and B for the cubic EOS form
    RT = R_GAS * T
    RT_sq = RT * RT
    if RT_sq == 0: # Avoid division by zero
        raise ValueError("R_GAS * T squared is zero, cannot calculate A.")
    A = a * P / RT_sq

    if RT == 0: # Avoid division by zero
        raise ValueError("R_GAS * T is zero, cannot calculate B.")
    B = b * P / RT

    # Coefficients of the cubic equation in Z: Z^3 + c2*Z^2 + c1*Z + c0 = 0
    c2 = -(1 - B)
    c1 = A - 3*B**2 - 2*B
    c0 = -(A*B - B**2 - B**3)

    coeffs = [1, c2, c1, c0] # Coefficients for numpy.roots

    # Solve the cubic equation using numpy.roots
    roots = np.roots(coeffs)

    # Filter for real roots (imaginary part close to zero)
    real_roots = roots[np.abs(roots.imag) < 1e-10].real

    # Select the physically meaningful root
    if len(real_roots) == 0:
         # If no real roots found, raise an error
         min_imag = np.min(np.abs(roots.imag)) if len(roots)>0 else np.inf
         raise ValueError(f"PR EOS Cubic Solver: No real roots found for Z. Min imaginary part: {min_imag:.2e}")

    # Filter roots to be physically possible (molar volume v > b, which implies Z > B)
    valid_roots = real_roots[real_roots > B]

    if len(valid_roots) == 0:
        # If no roots are strictly greater than B, handle potential issues
        max_real_root = np.max(real_roots) if len(real_roots) > 0 else -np.inf
        # Check if the largest real root is very close to B (might occur at high density)
        if np.isclose(max_real_root, B, rtol=1e-6):
            warnings.warn(f"PR EOS Solver: Largest real root Z ({max_real_root:.5f}) is very close to B ({B:.5f}). "
                          f"This might indicate high density or liquid state where PR is less accurate. Using this root.", stacklevel=2)
            Z = max_real_root
        else:
            # Otherwise, issue a stronger warning as the result might be non-physical
            warnings.warn(f"PR EOS Solver: No roots found with Z > B (B={B:.5f}). Real roots: {real_roots}. "
                          f"Returning the largest real root found ({max_real_root:.5f}) but it might be non-physical.",
                          stacklevel=2)
            Z = max_real_root # Fallback: return the largest real root found

    elif len(valid_roots) == 1:
        # If only one valid root, use it
        Z = valid_roots[0]
    else:
        # Multiple valid roots typically correspond to liquid and vapor phases
        # By convention, choose the largest Z root (vapor/gas/supercritical phase).
        Z = np.max(valid_roots)
        # If liquid phase is expected/desired, one might use: Z = np.min(valid_roots)

    return Z


def calculate_departure_functions(T: float, P: float, Z: float, a: float, b: float, da_dT: float) -> dict:
    """
    Calculate enthalpy and entropy departure functions using PR EOS.
    Args:
        T: Temperature (K)
        P: Pressure (Pa)
        Z: Compressibility factor
        a: PR EOS parameter a(T)
        b: PR EOS parameter b
        da_dT: Temperature derivative of a(T)

    Returns:
        Dictionary containing 'h_dep' (J/mol) and 's_dep' (J/(mol·K))
    """
    # Basic input validation
    if R_GAS <= 0 or T <= 0 or b <= 0:
         raise ValueError("R_GAS, T, and b must be positive for departure function calculation.")

    RT = R_GAS * T
    # Calculate dimensionless group B again
    B = b * P / RT

    # Calculate the common factor involving the logarithm term in departure functions
    sqrt2 = np.sqrt(2)
    denom_log_factor = 2 * sqrt2 * b # Denominator factor 2*sqrt(2)*b
    if abs(denom_log_factor) < 1e-20: # Check if denominator is near zero
         raise ValueError("Parameter 'b' is near zero, cannot compute departure functions.")

    # Calculate the argument of the logarithm term, handling potential issues
    term_num = Z + (1 + sqrt2) * B
    term_den = Z + (1 - sqrt2) * B

    log_term = np.nan # Initialize log_term as NaN
    if abs(term_den) < 1e-20: # Check for near-zero denominator
        warnings.warn("Near zero denominator in departure function log term calculation.", stacklevel=2)
        # Result approaches +/- infinity depending on numerator sign
        log_term = np.inf if term_num > 0 else -np.inf
    else:
        log_term_arg = term_num / term_den # Calculate the argument
        if log_term_arg <= 0: # Check if argument is non-positive
            warnings.warn(f"Non-positive argument ({log_term_arg:.2e}) in departure function log term. Z={Z:.4f}, B={B:.4f}. Result set to NaN.", stacklevel=2)
            # log_term remains NaN
        else:
            log_term = np.log(log_term_arg) # Calculate the logarithm if argument is positive

    # Calculate Enthalpy Departure (h - h^ig) using the PR EOS formula
    # h_dep = RT(Z-1) + (T * da_dT - a) / (2*sqrt(2)*b) * log(...)
    h_dep = RT * (Z - 1) + (T * da_dT - a) / denom_log_factor * log_term

    # Calculate Entropy Departure (s - s^ig) using the PR EOS formula
    # s_dep = R * ln(Z - B) + (da_dT / (2*sqrt(2)*b)) * log(...)

    # Handle the logarithm of (Z - B)
    log_Z_minus_B = np.nan # Initialize as NaN
    Z_minus_B = Z - B
    if Z_minus_B <= 0: # Check if argument is non-positive
        warnings.warn(f"Non-positive argument (Z-B = {Z_minus_B:.2e}) in departure function log(Z-B). Z={Z:.4f}, B={B:.4f}. Result set to NaN.", stacklevel=2)
        # log_Z_minus_B remains NaN
    else:
        log_Z_minus_B = np.log(Z_minus_B) # Calculate log if argument is positive

    # Calculate the entropy departure
    s_dep = R_GAS * log_Z_minus_B + (da_dT / denom_log_factor) * log_term

    # Final check for NaN results which might indicate upstream issues (e.g., invalid Z)
    if np.isnan(h_dep) or np.isnan(s_dep):
        warnings.warn("NaN detected in departure function calculation result.", stacklevel=2)

    # Return calculated departure functions
    return {'h_dep': h_dep, 's_dep': s_dep}


# --- Main Calculation Function ---

def calculate_real_fluid_properties(
    T: float, P: float, Tc: float, Pc: float, omega: float,
    nasa_coeffs_low: np.ndarray, nasa_coeffs_high: np.ndarray,
    nasa_T_params: tuple,
    h_offset: float = 0.0,                          # Offset to add for target reference
    s_offset: float = 0.0                           # Offset to add for target reference
    ) -> dict:
    """
    Calculates real fluid enthalpy and entropy using PR EOS and NASA polynomials,
    applying offsets to align with a target reference state (e.g., IIR).

    Args:
        T: Target Temperature (K)
        P: Target Pressure (Pa)
        Tc: Critical Temperature (K)
        Pc: Critical Pressure (Pa)
        omega: Acentric factor
        nasa_coeffs_low: Low-T NASA coefficients [a1..a7]
        nasa_coeffs_high: High-T NASA coefficients [a1..a7]
        nasa_T_params: Tuple (Tmin, Tmid, Tmax) for NASA polynomials (K)
        nasa_Cp_limits: Tuple (Cp0, CpInf) for NASA polynomials (J/mol K)
        T_ref: Reference temperature for internal ideal gas integration (K)
        P_ref: Reference pressure for internal ideal gas integration (Pa)
        h_ref: Reference enthalpy for internal ideal gas integration (J/mol)
        s_ref: Reference entropy for internal ideal gas integration (J/(mol·K))
        h_offset (float, optional): Enthalpy offset (J/mol) to add to the final result
                                     to match the target reference state. Defaults to 0.0.
        s_offset (float, optional): Entropy offset (J/(mol·K)) to add to the final result
                                     to match the target reference state. Defaults to 0.0.

    Returns:
        Dictionary with:
        'h': Real enthalpy (J/mol), shifted by h_offset.
        's': Real entropy (J/(mol·K)), shifted by s_offset.
        'h_internal': Real enthalpy relative to internal ideal gas ref (J/mol).
        's_internal': Real entropy relative to internal ideal gas ref (J/(mol·K)).
        'h_ig', 's_ig', 'h_dep', 's_dep', 'Z', 'eos_params'.
    """
    Tmin, Tmid, Tmax = nasa_T_params

    # --- Basic Input validation ---
    if T <= 0 or Tc <= 0:
        raise ValueError("Temperatures T and Tc must be positive.")
    if P < 0 or Pc <= 0 :
        if P < 0: raise ValueError("Pressure P cannot be negative.")
        if Pc <= 0: raise ValueError("Critical Pressure Pc must be positive.")

    # --- Initialize results to NaN for robustness ---
    h_ig, s_ig, Z, h_dep, s_dep = np.nan, np.nan, np.nan, np.nan, np.nan
    eos_params = {}
    h_internal, s_internal = np.nan, np.nan
    h_final, s_final = np.nan, np.nan

    try:
        # 1. Calculate Ideal Gas Properties (relative to internal T_ref, P_ref, h_ref, s_ref)
        #h_ig = calculate_hig(T, T_ref, h_ref, nasa_coeffs_low, nasa_coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf)
        #s_ig = calculate_sig(T, P, T_ref, P_ref, s_ref, nasa_coeffs_low, nasa_coeffs_high, Tmin, Tmid, Tmax, Cp0, CpInf)

        h_ig = calculate_absolute_hig(T, nasa_coeffs_low, nasa_coeffs_high, Tmid, Tmin, Tmax)
        s_ig = calculate_absolute_sig(P, T, nasa_coeffs_low, nasa_coeffs_high, Tmid, Tmin, Tmax)
        # 2. Calculate EOS Parameters
        eos_params = calculate_pr_eos_params(T, Tc, Pc, omega)
        a, b, da_dT = eos_params['a'], eos_params['b'], eos_params['da_dT']

        # 3. Solve for Compressibility Factor Z
        # Assuming solve_pr_eos_Z handles phase selection or returns relevant Z
        Z = solve_pr_eos_Z(T, P, a, b)

        # 4. Calculate Departure Functions (only if Z is valid)
        if np.isfinite(Z):
             departure = calculate_departure_functions(T, P, Z, a, b, da_dT)
             h_dep = departure['h_dep']
             s_dep = departure['s_dep']
        else:
             warnings.warn(f"Z is NaN or non-finite at T={T:.2f}, P={P/1e5:.2f}. Cannot calculate departures.", stacklevel=2)

        # 5. Calculate Real Fluid Properties (relative to internal ideal gas reference)
        if np.isfinite(h_ig) and np.isfinite(h_dep):
            h_internal = h_ig + h_dep
        elif np.isnan(h_dep):
             # Only warn if h_ig was valid but h_dep calculation failed/was skipped
             if np.isfinite(h_ig):
                 warnings.warn("h_dep is NaN, internal enthalpy cannot be computed accurately.", stacklevel=2)

        if np.isfinite(s_ig) and np.isfinite(s_dep):
            s_internal = s_ig + s_dep
        elif np.isnan(s_dep):
             if np.isfinite(s_ig):
                 warnings.warn("s_dep is NaN, internal entropy cannot be computed accurately.", stacklevel=2)

        # 6. Apply offset to get final values relative to the target reference state
        if np.isfinite(h_internal):
            h_final = h_internal + h_offset
        if np.isfinite(s_internal):
            s_final = s_internal + s_offset

    except Exception as e:
         warnings.warn(f"Error during property calculation at T={T:.2f}, P={P/1e5:.2f}: {e}", stacklevel=2)
         # Values will remain NaN

    # Return all calculated values in a dictionary
    return {
        'h': h_final,          # Final, shifted enthalpy
        's': s_final,          # Final, shifted entropy
        'h_internal': h_internal,# Value relative to internal ideal gas ref
        's_internal': s_internal, # Value relative to internal ideal gas ref
        'h_ig': h_ig,
        's_ig': s_ig,
        'h_dep': h_dep,
        's_dep': s_dep,
        'Z': Z,
        'eos_params': eos_params
    }

# --- Example Usage Script ---
if __name__ == "__main__":
    # Example: Methane (CH4) - Properties
    # Using NASA-7 coefficients from NASA Glenn Database / NASA-TM-4513.pdf
    # Source: https://shepherd.caltech.edu/EDL/PublicResources/sdt/refs/NASA-TM-4513.pdf (via user)
    # These coefficients follow the standard NASA 7-coefficient polynomial format.
    methane_nasa_coeffs_low = np.array([
        5.14987613E+00, -1.36711480E-02, 4.91800599E-05, -4.84743026E-08,
        1.66693956E-11, -1.02466476E+04, -4.64130376E+00
    ]) # a1-a7 for 200-1000 K

    methane_nasa_coeffs_high = np.array([
        1.68347883E+00, 1.02007430E-02, -3.87501986E-06, 6.78558566E-10,
        -4.50342312E-14, -1.00807876E+04, 9.62339497E+00
    ]) # a1-a7 for 1000-6000 K

    methane_nasa_T_params = (200.0, 1000.0, 6000.0)  # Tmin, Tmid, Tmax (K) for these coefficients
    methane_nasa_Cp_limits = (0.0, 0.0)  # Cp0, CpInf (not used in calculation)

    # Define substance properties, using CoolProp values for critical params for consistency
    methane_props = {
        'name': 'Methane',          # Name used for CoolProp calls
        'Tc': 190.564,              # Critical Temperature (K) from CoolProp
        'Pc': 45.992e5,             # Critical Pressure (Pa) from CoolProp
        'omega': 0.01142,           # Acentric factor from CoolProp
        'nasa_coeffs_low': methane_nasa_coeffs_low,
        'nasa_coeffs_high': methane_nasa_coeffs_high,
        'nasa_T_params': methane_nasa_T_params,
        'nasa_Cp_limits': methane_nasa_Cp_limits
    }

    # Define target state and reference state for comparison
    T_target = 300.0  # Target Temperature (K)
    P_target = 50e5   # Target Pressure (Pa = 50 bar)
    T_ref = 298.15    # Reference Temperature (K)
    P_ref = 1e5       # Reference Pressure (Pa = 1 bar)

    # Define the reference state for the ideal gas calculation within our model
    # This sets the datum (H=0, S=0) for the ideal gas part
    T_ref_ideal = 298.15
    P_ref_ideal = 100000.0 # Pa (1 bar)
    h_ref_ideal = 0.0
    s_ref_ideal = 0.0

    # Print header for the comparison run
    print(f"\nComparing PR+NASA (NASA Glenn coeffs) vs CoolProp for Methane")
    print(f"Target State: T={T_target} K, P={P_target/1e5:.1f} bar")
    print(f"Reference State for Delta Calculation: T={T_ref} K, P={P_ref/1e5:.1f} bar")
    print("-" * 60)

    try:
        # --- Custom PR+NASA Calculation ---
        # Calculate properties at the target state
        results_target = calculate_real_fluid_properties(
            T=T_target, P=P_target,
            Tc=methane_props['Tc'],
            Pc=methane_props['Pc'],
            omega=methane_props['omega'],
            nasa_coeffs_low=methane_props['nasa_coeffs_low'],
            nasa_coeffs_high=methane_props['nasa_coeffs_high'],
            nasa_T_params=methane_props['nasa_T_params']
        )

        # Calculate properties at the reference state (for delta calculation)
        results_ref = calculate_real_fluid_properties(
            T=T_ref, P=P_ref, # Use the comparison reference state T/P
            Tc=methane_props['Tc'],
            Pc=methane_props['Pc'],
            omega=methane_props['omega'],
            nasa_coeffs_low=methane_props['nasa_coeffs_low'],
            nasa_coeffs_high=methane_props['nasa_coeffs_high'],
            nasa_T_params=methane_props['nasa_T_params']
        )

        # --- CoolProp Calculation ---
        # Get properties from CoolProp at target and reference states
        Z_pr = results_target['Z'] # Z from PR+NASA model at target state
        Z_cp = CP.PropsSI('Z', 'T', T_target, 'P', P_target, 'Methane') # Z from CoolProp

        # Calculate enthalpy change (Target - Ref) for both models
        # Ensure results are valid numbers before subtraction
        h_pr_target = results_target.get('h', np.nan)
        h_pr_ref_state = results_ref.get('h', np.nan)
        h_pr_delta = h_pr_target - h_pr_ref_state if np.isfinite(h_pr_target) and np.isfinite(h_pr_ref_state) else np.nan

        h_cp_target = CP.PropsSI('Hmolar', 'T', T_target, 'P', P_target, 'Methane') # J/mol
        h_cp_ref_state = CP.PropsSI('Hmolar', 'T', T_ref, 'P', P_ref, 'Methane')
        h_cp_delta = h_cp_target - h_cp_ref_state

        # Calculate entropy change (Target - Ref) for both models
        s_pr_target = results_target.get('s', np.nan)
        s_pr_ref_state = results_ref.get('s', np.nan)
        s_pr_delta = s_pr_target - s_pr_ref_state if np.isfinite(s_pr_target) and np.isfinite(s_pr_ref_state) else np.nan

        s_cp_target = CP.PropsSI('Smolar', 'T', T_target, 'P', P_target, 'Methane') # J/(mol*K)
        s_cp_ref_state = CP.PropsSI('Smolar', 'T', T_ref, 'P', P_ref, 'Methane')
        s_cp_delta = s_cp_target - s_cp_ref_state

        # --- Comparison Output ---
        print("\nComparison of Results:")
        print(f"{'Property':<20} {'PR+NASA':>12} {'CoolProp':>12} {'% Diff':>10}")
        print("-" * 55)

        # Helper function to print comparison lines, handling potential NaN values
        def print_comparison(name, pr_val, cp_val, unit=""):
            diff_str = "   N/A  " # Default string for difference
            # Calculate % difference only if both values are finite and cp_val is non-zero
            if np.isfinite(pr_val) and np.isfinite(cp_val) and cp_val != 0:
                diff = 100 * (pr_val - cp_val) / cp_val
                diff_str = f"{diff:>9.2f}%"
            elif not np.isfinite(pr_val) or not np.isfinite(cp_val):
                 diff_str = "  NaN   " # Indicate if either value is NaN

            # Format values for printing, showing NaN if applicable
            pr_val_str = f"{pr_val:>11.4f}" if np.isfinite(pr_val) else "    NaN    "
            cp_val_str = f"{cp_val:>11.4f}" if np.isfinite(cp_val) else "    NaN    "

            # Print the formatted comparison line
            print(f"{name:<20} {pr_val_str} {cp_val_str} {diff_str} {unit}")

        # Print the comparison for Z factor, Delta H, and Delta S
        print_comparison("Z factor", Z_pr, Z_cp)
        print_comparison("ΔH", h_pr_delta/1000, h_cp_delta/1000, "kJ/mol") # Convert J to kJ
        print_comparison("ΔS", s_pr_delta, s_cp_delta, "J/mol·K")

        # Print departure function contributions from the PR+NASA model at the target state
        print("\nDeparture Function Contributions (PR EOS @ Target):")
        h_dep_target = results_target.get('h_dep', np.nan) # Use .get for safety if key missing
        s_dep_target = results_target.get('s_dep', np.nan)
        print(f"H departure: {h_dep_target/1000 if not np.isnan(h_dep_target) else 'NaN':.4f} kJ/mol") # Convert J to kJ
        print(f"S departure: {s_dep_target if not np.isnan(s_dep_target) else 'NaN':.4f} J/mol·K")

        # Print ideal gas contributions change between ref and target states for verification
        print("\nIdeal Gas Contributions (Change Target - Ref):")
        h_ig_target = results_target.get('h_ig', np.nan)
        h_ig_ref_state = results_ref.get('h_ig', np.nan)
        s_ig_target = results_target.get('s_ig', np.nan)
        s_ig_ref_state = results_ref.get('s_ig', np.nan)

        # Calculate and print ideal gas enthalpy change
        if np.isfinite(h_ig_target) and np.isfinite(h_ig_ref_state):
             print(f"H_ig change: {(h_ig_target - h_ig_ref_state)/1000:.4f} kJ/mol") # Convert J to kJ
        else:
             print("H_ig change: NaN")

        # Calculate and print ideal gas entropy change
        if np.isfinite(s_ig_target) and np.isfinite(s_ig_ref_state):
            # Note: s_ig includes the pressure term R*ln(P/Pref), so this change includes T and P effects
            print(f"S_ig change: {s_ig_target - s_ig_ref_state:.4f} J/mol·K")
        else:
            print("S_ig change: NaN")


    except ImportError:
        # Handle error if CoolProp is not installed
        print("\nError: CoolProp not installed. Please run: pip install coolprop")
    except Exception as e:
        # Handle any other unexpected errors during execution
        print(f"\nAn unexpected error occurred: {str(e)}")
        traceback.print_exc() # Print detailed traceback for debugging

