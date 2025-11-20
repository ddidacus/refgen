import numpy as np
import os
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
import traceback
from scipy.optimize import root_scalar
import warnings

# Constants
SQRT2 = np.sqrt(2.0) 

from departure import (
    calculate_real_fluid_properties,
    calculate_pr_eos_params,
    calculate_departure_functions,
    calculate_absolute_hig,
    calculate_absolute_sig,
    R_GAS
)


# --- Helper function to solve PR EOS for Z (returning liq/vap roots) ---
# (Same helper function as in departure.py, but adapted as need to get Z_liq and Z_vap)
def solve_pr_eos_Z_liq_vap(T: float, P: float, a: float, b: float) -> tuple[float, float]:
    """Solves the cubic Peng-Robinson Equation of State (PR EOS) for the
    compressibility factor Z, returning the liquid and vapor roots.

    The function attempts to find all real roots of the cubic PR EOS.
    Physical roots must satisfy Z > B (where B is the EOS parameter b*P/(R*T)).
    If two or more valid roots are found, the smallest is considered the liquid
    phase compressibility (Z_liq) and the largest is considered the vapor
    phase compressibility (Z_vap).

    Args:
        T (float): Absolute temperature (K).
        P (float): Absolute pressure (Pa).
        a (float): Peng-Robinson EOS temperature-dependent attraction parameter (Pa*(m^3/mol)^2).
        b (float): Peng-Robinson EOS covolume parameter (m^3/mol).

    Returns:
        tuple[float, float]: A tuple containing (Z_liq, Z_vap).
                             Returns (np.nan, np.nan) if:
                             - Calculation fails (e.g., RT=0, P<=0).
                             - Fewer than two valid real roots are found (indicating
                               a single-phase region or issues near the critical point
                               for phase envelope calculations).
    """
    RT = R_GAS * T
    if RT == 0: return (np.nan, np.nan)
    # Guard against invalid P (e.g., negative from extrapolation)
    if P <= 0: return (np.nan, np.nan)

    A = a * P / (RT**2)
    B = b * P / RT

    # Coefficients of the cubic equation in Z: Z^3 + c2*Z^2 + c1*Z + c0 = 0
    c2 = -(1 - B)
    c1 = A - 3*B**2 - 2*B
    c0 = -(A*B - B**2 - B**3)
    coeffs = [1, c2, c1, c0]

    roots = np.roots(coeffs)
    # Increased tolerance slightly for finding real roots
    real_roots = roots[np.abs(roots.imag) < 1e-8].real
        # Physical roots must have V > b -> Z > B (ensure B is valid)
    valid_roots = real_roots[real_roots > B] if B < 1 else real_roots[real_roots > 0] # Relax slightly if B>=1 (high P)
    if len(valid_roots) >= 2:
        Z_liq = np.min(valid_roots)
        Z_vap = np.max(valid_roots)
        # Basic check: Z_liq should generally be < 1, Z_vap near 1 or less
        # if Z_liq > 1.1 or Z_vap > 1.1:
        #      print(f"Warning: Unusual Z values T={T:.2f}, P={P/1e5:.3f}, Zl={Z_liq:.4f}, Zv={Z_vap:.4f}")
        return Z_liq, Z_vap
    elif len(valid_roots) == 1:
            # Near critical point or single phase - return NaN, NaN for dome plotting
        #print(f"Warning: Expected 2 valid roots at T={T:.2f}, P={P/1e5:.3f} bar, got {len(valid_roots)}. Roots: {valid_roots}")
        return (np.nan, np.nan) # Indicate failure to find two distinct roots for phase envelope
    else: # No valid roots > B (or > 0 if B is large)
        #print(f"Warning: No valid roots (Z>B or Z>0) at T={T:.2f}, P={P/1e5:.3f} bar. Real roots: {real_roots}, B={B:.4f}")
        return (np.nan, np.nan)


def calculate_ln_phi_pr(T, P, Z, a, b):
    """Calculates the natural logarithm of the fugacity coefficient (ln(phi))
    using the Peng-Robinson Equation of State (PR EOS).

    The fugacity coefficient is a measure of the deviation of a real fluid's
    fugacity from its pressure, indicating non-ideal behavior.

    Args:
        T (float): Absolute temperature (K).
        P (float): Absolute pressure (Pa).
        Z (float): Compressibility factor (dimensionless), specific to the phase
                   (liquid or vapor) for which ln(phi) is being calculated.
        a (float): Peng-Robinson EOS temperature-dependent attraction parameter (Pa*(m^3/mol)^2).
        b (float): Peng-Robinson EOS covolume parameter (m^3/mol).

    Returns:
        float: The natural logarithm of the fugacity coefficient, ln(phi).
               Returns np.nan if the calculation fails due to invalid inputs
               (e.g., P<=0, T<=0, RT=0), mathematical errors (e.g., log of
               a non-positive number, division by zero), or if Z is not physically
               meaningful (e.g., Z <= B).
    """
    if P <= 0 or T <= 0: return np.nan
    RT = R_GAS * T
    if RT == 0: return np.nan

    A = a * P / (RT**2)
    B = b * P / RT

    # --- Input validation and term calculation ---
    Z_minus_B = Z - B
    # Use tolerance to avoid issues exactly at boundaries
    if Z_minus_B <= 1e-10: return np.nan

    log_term_denom = Z + (1.0 - SQRT2) * B
    if log_term_denom <= 1e-10: return np.nan

    log_term_num = Z + (1.0 + SQRT2) * B
    if log_term_num <= 1e-10: return np.nan # Argument must be positive

    log_term_arg = log_term_num / log_term_denom

    # Denominator of the coefficient A / (2*sqrt(2)*B)
    denom_coeff = 2.0 * SQRT2 * B
    if abs(denom_coeff) < 1e-15:
        # Handle B->0 limit (should approach ideal gas, ln(phi)=0)
        # If B is tiny, the A/B term dominates unless ln() goes to zero faster.
        # It's safer to return NaN or handle ideal gas case explicitly if needed.
        if B < 1e-12 and abs(Z - 1.0) < 1e-6: # Check if close to ideal gas
            return 0.0
        return np.nan # Avoid division by zero

    # --- Calculate ln(phi) ---
    try:
        # Use np.log for natural logarithm
        ln_term2 = np.log(Z_minus_B)
        ln_term3_arg = np.log(log_term_arg)

        term1 = Z - 1.0
        term3_coeff = A / denom_coeff
        ln_phi = term1 - ln_term2 - term3_coeff * ln_term3_arg

        # Check for non-finite results from log operations
        if not np.isfinite(ln_phi):
            # This can happen if args to log were valid but result is huge/invalid
            return np.nan
        return ln_phi

    except (ValueError, OverflowError, RuntimeWarning) as e:
        # Catch math errors (e.g., log of neg number if checks failed)
        # print(f"Warning: Math error in ln_phi calc: {e}. T={T:.2f}, P={P:.2f}, Z={Z:.4f}")
        return np.nan

def objective_function_psat(P_trial, T_target, a, b):
    """Objective function for saturation pressure (P_sat) root finding.

    This function calculates the difference between the natural logarithm of
    the fugacity coefficient of the liquid phase (ln(phi_liq)) and that of
    the vapor phase (ln(phi_vap)) at a given target temperature (T_target)
    and a trial pressure (P_trial). The saturation pressure is the pressure
    at which this difference is zero (i.e., phi_liq = phi_vap).

    Args:
        P_trial (float): The trial pressure (Pa) at which to evaluate the
                         fugacity coefficients.
        T_target (float): The target temperature (K) for which P_sat is sought.
        a (float): Peng-Robinson EOS temperature-dependent attraction parameter (Pa*(m^3/mol)^2)
                   evaluated at T_target.
        b (float): Peng-Robinson EOS covolume parameter (m^3/mol).

    Returns:
        float: The difference (ln(phi_liq) - ln(phi_vap)).
               Returns a large positive value (1e10) if:
               - P_trial is not positive.
               - Two distinct liquid and vapor compressibility roots (Z_liq, Z_vap)
                 cannot be found at (T_target, P_trial).
               - Calculation of ln(phi_liq) or ln(phi_vap) fails.
    """
    if P_trial <= 0: # Pressure must be positive
        return 1e10 # Return large positive value to push solver away

    # Find Z_liq and Z_vap at the trial pressure P_trial and target T_target
    # It's crucial this uses the same PR solver logic as the property calculations
    Z_liq, Z_vap = solve_pr_eos_Z_liq_vap(T_target, P_trial, a, b)

    # Check if two distinct roots were found
    if np.isnan(Z_liq) or np.isnan(Z_vap) or abs(Z_liq - Z_vap) < 1e-6:
        # If not in two-phase region at this P_trial, return large value.
        # The sign helps guide solvers like brentq if a bracket is known.
        # Generally: ln(phi_liq) > ln(phi_vap) below Psat (P_trial too low) -> diff > 0
        # Generally: ln(phi_liq) < ln(phi_vap) above Psat (P_trial too high) -> diff < 0
        # If we don't know which root was found (if any), returning large positive is safer.
        return 1e10

    # Calculate ln(phi) for both phases
    ln_phi_liq = calculate_ln_phi_pr(T_target, P_trial, Z_liq, a, b)
    ln_phi_vap = calculate_ln_phi_pr(T_target, P_trial, Z_vap, a, b)

    # Check if fugacity calculations succeeded
    if np.isnan(ln_phi_liq) or np.isnan(ln_phi_vap):
        # print(f"Warning: NaN fugacity coeff calculation at T={T_target:.2f}, P_trial={P_trial/1e5:.4f} bar")
        return 1e10 # Return large value if calculation failed

    # Return the difference (the function whose root is P_sat)
    return ln_phi_liq - ln_phi_vap

def calculate_psat_pr(T, Tc, Pc, omega, initial_guess_P=None, tol=1e-7):
    """Calculates saturation pressure P_sat (Pa) at a given temperature T (K)
    using the Peng-Robinson EOS.

    This is achieved by finding the pressure where the fugacity coefficients
    of the liquid and vapor phases are equal. The `scipy.optimize.root_scalar`
    function with the 'secant' method is used to find this pressure.

    Args:
        T (float): Target temperature (K) for which P_sat is to be calculated.
                   Must be below the critical temperature Tc.
        Tc (float): Critical temperature of the fluid (K).
        Pc (float): Critical pressure of the fluid (Pa).
        omega (float): Acentric factor of the fluid (dimensionless).
        initial_guess_P (float, optional): Initial guess for P_sat (Pa).
                                           If None or non-positive, an estimate is
                                           generated using the Lee-Kesler correlation
                                           or a simpler exponential form.
                                           Defaults to None.
        tol (float, optional): Tolerance for the root solver (both absolute `xtol`
                               and relative `rtol`). Defaults to 1e-7.

    Returns:
        float: Calculated saturation pressure P_sat (Pa).
               Returns np.nan if:
               - T is not below Tc or T <= 0.
               - EOS parameters 'a' or 'b' cannot be calculated.
               - The root-finding solver fails to converge.
               - The converged P_sat is non-physical (<=0 or >=Pc).
               - A final check for two distinct Z roots at the converged P_sat fails.
    """
    # Basic validation
    if T >= Tc or T <= 0: return np.nan

    # 1. Calculate T-dependent EOS parameters 'a' and 'b'
    try:
        # Need 'a' and 'b' at the target temperature T
        eos_params = calculate_pr_eos_params(T, Tc, Pc, omega)
        a = eos_params['a']
        b = eos_params['b']
    except ValueError as e:
        # print(f"Warning: Failed to calculate EOS params at T={T:.2f} for Psat: {e}")
        return np.nan

    # 2. Estimate Initial Guess for P_sat if needed
    if initial_guess_P is None or initial_guess_P <= 0:
        Tr = T / Tc
        # Lee-Kesler correlation guess based on acentric factor
        # Empirically derived constants, adjust if needed.
        f0 = 5.92714 - 6.09648 / Tr - 1.28862 * np.log(Tr) + 0.169347 * Tr**6
        f1 = 15.2518 - 15.6875 / Tr - 13.4721 * np.log(Tr) + 0.43577 * Tr**6
        Pr_guess = np.exp(f0 + omega * f1)
        P_sat_guess = Pr_guess * Pc

        # Fallback/simpler guess if Lee-Kesler fails (e.g., log(Tr) invalid if Tr<=0)
        if not np.isfinite(P_sat_guess) or P_sat_guess <=0 :
             P_sat_guess = Pc * np.exp(5.37 * (1 + omega) * (1 - 1/Tr)) # Simpler form

        # Clamp the guess to avoid extreme values
        P_sat_guess = max(1.0, min(P_sat_guess, Pc * 0.999)) # Min 1 Pa, Max near Pc
        # print(f"T={T:.2f}K, Estimated Psat Guess: {P_sat_guess/1e5:.4f} bar")
    else:
        P_sat_guess = max(1.0, initial_guess_P) # Ensure guess is positive

    # 3. Find the root P using the Secant method
    try:
        args = (T, a, b)
        
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize._root_scalar")
            sol = root_scalar(
                objective_function_psat,
                args=args,
                method='secant',
                x0=P_sat_guess,
                xtol=tol,
                rtol=tol,
                maxiter=200
            )

        if sol.converged:
            p_sat_found = sol.root
            # Add extra check for physical validity
            if p_sat_found <= 0 or p_sat_found >= Pc:
                #print(f"  Warning: Secant converged to non-physical P={p_sat_found:.3e} at T={T:.2f}K")
                return np.nan

            # Final check: does this Psat yield two valid Z roots?
            Zl_final, Zv_final = solve_pr_eos_Z_liq_vap(T, p_sat_found, a, b)
            if np.isnan(Zl_final) or np.isnan(Zv_final):
                #print(f"  Warning: Secant converged (P={p_sat_found/1e5:.4f} bar at T={T:.2f}K), but failed final Z check.")
                return np.nan
            return p_sat_found
        else:
            #print(f"  Warning: Secant solver failed to converge at T={T:.2f}K. Flag: {sol.flag}")
            return np.nan

    except Exception as e:
        # Catch any unexpected errors during solving
        #print(f"  ERROR: Unexpected error during Secant Psat calculation for T={T:.2f}K: {e}")
        # traceback.print_exc()
        return np.nan
    
def calculate_saturation_dome(Tc, Pc, omega, T_triple, fluid_name, fluid_props, h_offset, s_offset):
    """Calculates saturation properties along the vapor-liquid equilibrium (VLE)
    curve for a given fluid.

    It uses a custom Peng-Robinson (PR) EOS based model combined with NASA
    polynomials for ideal gas properties. For comparison, it also retrieves
    saturation properties from the CoolProp library.

    The function iterates over a temperature range from near the fluid's triple
    point to near its critical point. At each temperature:
    1.  The saturation pressure (P_sat) is calculated using the PR EOS by
        solving for the pressure where liquid and vapor fugacity coefficients
        are equal (via `calculate_psat_pr`).
    2.  Saturated liquid and vapor molar enthalpies (h_liq, h_vap) and
        molar entropies (s_liq, s_vap) are calculated using the custom model.
        This involves:
        -   Calculating ideal gas properties (h_ig, s_ig) using NASA polynomials
            (relative to an absolute reference state of elements at 298.15K, 1 atm).
        -   Calculating enthalpy and entropy departure functions based on the
            PR EOS at the calculated P_sat and current temperature.
        -   Summing ideal gas properties, departure functions, and applying the
            provided `h_offset` and `s_offset` to align with a desired
            reference state (e.g., IIR standard).
    3.  The saturation pressure and saturated liquid/vapor molar enthalpies and
        entropies are retrieved directly from CoolProp at the same temperature
        for comparison.

    Args:
        Tc (float): Critical temperature of the fluid (K).
        Pc (float): Critical pressure of the fluid (Pa).
        omega (float): Acentric factor of the fluid (dimensionless).
        T_triple (float): Triple point temperature of the fluid (K).
        fluid_name (str): Name of the fluid as recognized by CoolProp (e.g., 'R134a').
        fluid_props (dict): A dictionary containing detailed fluid properties, including:
            'Tc', 'Pc', 'omega': Critical parameters and acentric factor.
            'nasa_coeffs_low', 'nasa_coeffs_high': NASA polynomial coefficients.
            'nasa_T_params': Tuple (Tmin, Tmid, Tmax) for NASA polynomials.
            'MM': Molar mass (kg/mol).
            (Other parameters like 'T_ref_ideal', 'P_ref_ideal' if used by
             imported functions like `calculate_real_fluid_properties`).
        h_offset (float): Enthalpy offset (J/mol) to be added to the PR+NASA model's
                          enthalpy values to match a target reference state.
        s_offset (float): Entropy offset (J/mol-K) to be added to the PR+NASA model's
                          entropy values to match a target reference state.

    Returns:
        tuple: A tuple containing the following numpy arrays:
            - pressures_sat_pr (np.ndarray): Saturation pressures from PR model (Pa).
            - h_liq_pr (np.ndarray): Saturated liquid molar enthalpies from PR+NASA model (J/mol).
            - h_vap_pr (np.ndarray): Saturated vapor molar enthalpies from PR+NASA model (J/mol).
            - pressures_sat_cp (np.ndarray): Saturation pressures from CoolProp (Pa).
            - h_liq_cp (np.ndarray): Saturated liquid molar enthalpies from CoolProp (J/mol).
            - h_vap_cp (np.ndarray): Saturated vapor molar enthalpies from CoolProp (J/mol).
            - s_liq_pr (np.ndarray): Saturated liquid molar entropies from PR+NASA model (J/mol-K).
            - s_vap_pr (np.ndarray): Saturated vapor molar entropies from PR+NASA model (J/mol-K).
            - s_liq_cp (np.ndarray): Saturated liquid molar entropies from CoolProp (J/mol-K).
            - s_vap_cp (np.ndarray): Saturated vapor molar entropies from CoolProp (J/mol-K).
            - temps (np.ndarray): Temperatures at which properties were calculated (K).
            Points where calculations failed will contain np.nan.
    """
    # --- Calculation Loop ---
    print(f"Calculating Saturation Dome for {fluid_name} (P-H)...")
    # Temperature range: From slightly above triple point to slightly below critical point
    # Use more points near critical region by adjusting spacing if needed
    n_points = 150
    temps = np.linspace(T_triple + 0.1, Tc - 0.01, n_points) # Go closer to Tc
    #print(f'  Temperature range: {temps[0]:.2f}K to {temps[-1]:.2f}K ({n_points} points)')

    # Arrays for PR model results (using PR Psat)
    pressures_sat_pr = np.full(n_points, np.nan)
    h_liq_pr = np.full(n_points, np.nan)
    h_vap_pr = np.full(n_points, np.nan)
    s_liq_pr = np.full(n_points, np.nan)
    s_vap_pr = np.full(n_points, np.nan)
    v_vap_pr = np.full(n_points, np.nan)

    # Arrays for CoolProp comparison results (using CP Psat)
    pressures_sat_cp = np.full(n_points, np.nan)
    h_liq_cp = np.full(n_points, np.nan)
    h_vap_cp = np.full(n_points, np.nan)
    s_liq_cp = np.full(n_points, np.nan)
    s_vap_cp = np.full(n_points, np.nan)
    v_vap_cp = np.full(n_points, np.nan)

    # Initial guess for Psat calculation loop
    previous_psat_pr = None

    print("Starting saturation point calculations...")
    for i, T in enumerate(temps):
        # Status update
        #if i % 10 == 0: print(f"  Calculating point {i+1}/{n_points} (T={T:.2f}K)...")

        # --- Peng-Robinson P_sat Calculation ---
        P_sat_pr = calculate_psat_pr(T, Tc, Pc, omega, initial_guess_P=previous_psat_pr)
        #print(f'  P_sat_pr: {P_sat_pr/1e5:.4f} bar (T={T:.2f}K)')

        if np.isnan(P_sat_pr) or P_sat_pr <= 0:
             #print(f"  Warning: Failed to calculate PR P_sat at T={T:.2f}K. Skipping.")
             # Keep previous_psat_pr as is, might help next point? Or reset? Resetting might be safer.
             # previous_psat_pr = None
             continue # Skip this temperature point

        pressures_sat_pr[i] = P_sat_pr
        previous_psat_pr = P_sat_pr # Use successful value as next guess

        # --- Custom PR+NASA Property Calculation (using P_sat_pr) ---
        intermediate_results = calculate_real_fluid_properties(
            T=T, P=P_sat_pr, # Use the calculated PR Psat
            # Pass all required properties from fluid_props dict
            Tc=fluid_props['Tc'], Pc=fluid_props['Pc'], omega=fluid_props['omega'],
            nasa_coeffs_low=fluid_props['nasa_coeffs_low'],
            nasa_coeffs_high=fluid_props['nasa_coeffs_high'],
            nasa_T_params=fluid_props['nasa_T_params'],
            h_offset=h_offset, s_offset=s_offset,
        )

        h_ig = intermediate_results['h_ig']
        s_ig = intermediate_results['s_ig']
        
        eos_params = intermediate_results['eos_params'] # Contains a, b, da_dT needed below
        a = eos_params['a']
        b = eos_params['b']
        da_dT = eos_params['da_dT']

        # Use the Z solver for liq/vap roots at (T, P_sat_pr)
        Z_liq, Z_vap = solve_pr_eos_Z_liq_vap(T, P_sat_pr, a, b)
        
        # Calculate and store molar volume for vapor phase
        if not np.isnan(Z_vap):
            v_vap_pr[i] = Z_vap * R_GAS * T / P_sat_pr

        # Calculate departure functions
        dep_liq = calculate_departure_functions(T, P_sat_pr, Z_liq, a, b, da_dT)
        dep_vap = calculate_departure_functions(T, P_sat_pr, Z_vap, a, b, da_dT)

        h_dep_liq = dep_liq['h_dep']
        h_dep_vap = dep_vap['h_dep']
        s_dep_liq = dep_liq['s_dep']
        s_dep_vap = dep_vap['s_dep']

        # Calculate real enthalpies
        h_liq_pr[i] = h_ig + h_dep_liq + h_offset
        h_vap_pr[i] = h_ig + h_dep_vap + h_offset
        
        s_liq_pr[i] = s_ig + s_dep_liq + s_offset
        s_vap_pr[i] = s_ig + s_dep_vap + s_offset
        
        try:
            # Check if T is within CoolProp's valid range BEFORE calling PropsSI
            # Get Tcrit_cp only once if possible, or handle error if fluid_name is bad
            Tcrit_cp = CP.PropsSI('Tcrit', fluid_name) # Potential failure point too if fluid_name invalid
            Ttriple_cp = CP.PropsSI('Ttriple', fluid_name) # Or Tmin

            if T < Ttriple_cp or T > Tcrit_cp:
                 raise ValueError(f"Temperature {T:.2f} K is outside CoolProp range [{Ttriple_cp:.2f}, {Tcrit_cp:.2f}]")

            # If T is valid, proceed with calculations
            P_sat_cp = CP.PropsSI('P', 'T', T, 'Q', 0, fluid_name)
            pressures_sat_cp[i] = P_sat_cp
            h_liq_cp[i] = CP.PropsSI('Hmolar', 'T', T, 'Q', 0, fluid_name)
            h_vap_cp[i] = CP.PropsSI('Hmolar', 'T', T, 'Q', 1, fluid_name)
            s_liq_cp[i] = CP.PropsSI('Smolar', 'T', T, 'Q', 0, fluid_name)
            s_vap_cp[i] = CP.PropsSI('Smolar', 'T', T, 'Q', 1, fluid_name)
            # Calculate molar volume from molar density (Vmolar = 1/Dmolar)
            dmolar_vap_cp = CP.PropsSI('Dmolar', 'T', T, 'Q', 1, fluid_name)
            v_vap_cp[i] = 1.0 / dmolar_vap_cp if dmolar_vap_cp > 0 else np.nan
            print(f'v_vap_cp: {v_vap_cp[i]}')

        except ValueError as e_cp:
            # Catch CoolProp specific errors (out of range, etc.)
            # Don't print the full error maybe, just a concise warning
            # print(f"  Warning: CoolProp failed for T={T:.2f}K. Skipping CP point. Error: {e_cp}")
            if i % 10 == 0 or T > CP.PropsSI('Tcrit', fluid_name)*0.95: # Print only occasionally or near Tc
                 print(f"  Info: CoolProp saturation data unavailable for T={T:.2f}K.")
            # CoolProp arrays will keep np.nan for index i
            
    #print("Calculation finished. Preparing plot...")

    return (pressures_sat_pr, h_liq_pr, h_vap_pr, pressures_sat_cp, h_liq_cp, 
            h_vap_cp, s_liq_pr, s_vap_pr, v_vap_pr, s_liq_cp, s_vap_cp, v_vap_cp, temps)

def calculate_saturation_dome_pr(Tc, Pc, omega, T_triple, fluid_props, h_offset, s_offset):
    """Calculates saturation properties along the vapor-liquid equilibrium (VLE)
    curve for a given fluid.

    It uses a custom Peng-Robinson (PR) EOS based model combined with NASA
    polynomials for ideal gas properties. For comparison, it also retrieves
    saturation properties from the CoolProp library.
    """
    # --- Calculation Loop ---

    # Temperature range: From slightly above triple point to slightly below critical point
    # Use more points near critical region by adjusting spacing if needed
    n_points = 150
    temps = np.linspace(T_triple + 0.1, Tc - 0.01, n_points) # Go closer to Tc
    #print(f'  Temperature range: {temps[0]:.2f}K to {temps[-1]:.2f}K ({n_points} points)')

    # Arrays for PR model results (using PR Psat)
    pressures_sat_pr = np.full(n_points, np.nan)
    h_liq_pr = np.full(n_points, np.nan)
    h_vap_pr = np.full(n_points, np.nan)
    s_liq_pr = np.full(n_points, np.nan)
    s_vap_pr = np.full(n_points, np.nan)
    v_vap_pr = np.full(n_points, np.nan)

    # Initial guess for Psat calculation loop
    previous_psat_pr = None

    #print("Starting saturation point calculations...")
    for i, T in enumerate(temps):
        # Status update
        #if i % 10 == 0: print(f"  Calculating point {i+1}/{n_points} (T={T:.2f}K)...")

        # --- Peng-Robinson P_sat Calculation ---
        P_sat_pr = calculate_psat_pr(T, Tc, Pc, omega, initial_guess_P=previous_psat_pr)
        #print(f'  P_sat_pr: {P_sat_pr/1e5:.4f} bar (T={T:.2f}K)')

        if np.isnan(P_sat_pr) or P_sat_pr <= 0:
             #print(f"  Warning: Failed to calculate PR P_sat at T={T:.2f}K. Skipping.")
             # Keep previous_psat_pr as is, might help next point? Or reset? Resetting might be safer.
             # previous_psat_pr = None
             continue # Skip this temperature point

        pressures_sat_pr[i] = P_sat_pr
        previous_psat_pr = P_sat_pr # Use successful value as next guess

        # --- Custom PR+NASA Property Calculation (using P_sat_pr) ---
        intermediate_results = calculate_real_fluid_properties(
            T=T, P=P_sat_pr, # Use the calculated PR Psat
            # Pass all required properties from fluid_props dict
            Tc=fluid_props['Tc'], Pc=fluid_props['Pc'], omega=fluid_props['omega'],
            nasa_coeffs_low=fluid_props['nasa_coeffs_low'],
            nasa_coeffs_high=fluid_props['nasa_coeffs_high'],
            nasa_T_params=fluid_props['nasa_T_params'],
            h_offset=h_offset, s_offset=s_offset,
        )

        h_ig = intermediate_results['h_ig']
        s_ig = intermediate_results['s_ig']
        
        eos_params = intermediate_results['eos_params'] # Contains a, b, da_dT needed below
        a = eos_params['a']
        b = eos_params['b']
        da_dT = eos_params['da_dT']

        # Use the Z solver for liq/vap roots at (T, P_sat_pr)
        Z_liq, Z_vap = solve_pr_eos_Z_liq_vap(T, P_sat_pr, a, b)
        
        # Calculate and store molar volume for vapor phase
        if not np.isnan(Z_vap):
            v_vap_pr[i] = Z_vap * R_GAS * T / P_sat_pr

        # Calculate departure functions
        dep_liq = calculate_departure_functions(T, P_sat_pr, Z_liq, a, b, da_dT)
        dep_vap = calculate_departure_functions(T, P_sat_pr, Z_vap, a, b, da_dT)

        h_dep_liq = dep_liq['h_dep']
        h_dep_vap = dep_vap['h_dep']
        s_dep_liq = dep_liq['s_dep']
        s_dep_vap = dep_vap['s_dep']

        # Calculate real enthalpies
        h_liq_pr[i] = h_ig + h_dep_liq + h_offset
        h_vap_pr[i] = h_ig + h_dep_vap + h_offset
        
        s_liq_pr[i] = s_ig + s_dep_liq + s_offset
        s_vap_pr[i] = s_ig + s_dep_vap + s_offset
            
    #print("Calculation finished. Preparing plot...")

    return pressures_sat_pr, h_liq_pr, h_vap_pr, s_liq_pr, s_vap_pr, v_vap_pr, temps

    
def calculate_dome_error_stats(
    pressures_sat_pr, h_liq_pr, h_vap_pr, s_liq_pr, s_vap_pr,
    pressures_sat_cp, h_liq_cp, h_vap_cp, s_liq_cp, s_vap_cp,
    label="PR+NASA vs CoolProp"):
    """Calculates and prints error statistics comparing Peng-Robinson (PR) based
    model results against CoolProp reference data for saturation properties.

    The statistics calculated include Mean Squared Error (MSE), Root Mean
    Squared Error (RMSE), Mean Absolute Error (MAE), Mean Absolute Percentage
    Error (MAPE), Maximum Absolute Error, and Maximum Absolute Percentage Error.
    These are calculated for:
    1. Saturation Pressure (P_sat)
    2. Latent Heat of Vaporization (h_fg = h_vap - h_liq)
    3. Entropy of Vaporization (s_fg = s_vap - s_liq)

    Only points where both the PR model and CoolProp provide valid (non-NaN)
    data are included in the error calculations.

    Args:
        pressures_sat_pr (np.ndarray): Saturation pressures from PR model (Pa).
        h_liq_pr (np.ndarray): Saturated liquid molar enthalpies from PR+NASA model (J/mol).
        h_vap_pr (np.ndarray): Saturated vapor molar enthalpies from PR+NASA model (J/mol).
        s_liq_pr (np.ndarray): Saturated liquid molar entropies from PR+NASA model (J/mol-K).
        s_vap_pr (np.ndarray): Saturated vapor molar entropies from PR+NASA model (J/mol-K).
        pressures_sat_cp (np.ndarray): Saturation pressures from CoolProp (Pa).
        h_liq_cp (np.ndarray): Saturated liquid molar enthalpies from CoolProp (J/mol).
        h_vap_cp (np.ndarray): Saturated vapor molar enthalpies from CoolProp (J/mol).
        s_liq_cp (np.ndarray): Saturated liquid molar entropies from CoolProp (J/mol-K).
        s_vap_cp (np.ndarray): Saturated vapor molar entropies from CoolProp (J/mol-K).
        label (str, optional): A label for the comparison, used in print statements.
                               Defaults to "PR+NASA vs CoolProp".

    Returns:
        None: This function prints the error statistics to the console.
    """
    print(f"\n--- Calculating Error Statistics ({label}) ---")

    # --- 1. Saturation Pressure (P_sat) ---
    mask_p = np.isfinite(pressures_sat_pr) & np.isfinite(pressures_sat_cp)
    valid_pr_p = pressures_sat_pr[mask_p]
    valid_cp_p = pressures_sat_cp[mask_p]
    if len(valid_pr_p) > 0:
        mse_p = np.mean((valid_pr_p - valid_cp_p)**2)
        rmse_p = np.sqrt(mse_p)
        mae_p = np.mean(np.abs(valid_pr_p - valid_cp_p))
        # Avoid division by zero for MAPE
        non_zero_mask_p = valid_cp_p != 0
        mape_p = np.mean(np.abs((valid_pr_p[non_zero_mask_p] - valid_cp_p[non_zero_mask_p]) / valid_cp_p[non_zero_mask_p])) * 100
        max_abs_err_p = np.max(np.abs(valid_pr_p - valid_cp_p))
        max_ape_p = np.max(np.abs((valid_pr_p[non_zero_mask_p] - valid_cp_p[non_zero_mask_p]) / valid_cp_p[non_zero_mask_p])) * 100

        print("\nSaturation Pressure (P_sat):")
        print(f"  Mean Squared Error (MSE):     {mse_p:.4e} Pa^2")
        print(f"  Root Mean Squared Error (RMSE): {rmse_p/1e5:.4f} bar") # More readable units
        print(f"  Mean Absolute Error (MAE):      {mae_p/1e5:.4f} bar") # More readable units
        print(f"  Mean Abs Percentage Err (MAPE): {mape_p:.2f}%")
        print(f"  Max Absolute Error:           {max_abs_err_p/1e5:.4f} bar") # More readable units
        print(f"  Max Abs Percentage Error:     {max_ape_p:.2f}%")
        print(f"  (Compared {len(valid_pr_p)} valid points)")
    else:
        print("\nSaturation Pressure (P_sat): No valid points for comparison.")

    # --- 2. Latent Heat of Vaporization (h_fg) ---
    mask_h = np.isfinite(h_liq_pr) & np.isfinite(h_vap_pr) & np.isfinite(h_liq_cp) & np.isfinite(h_vap_cp)
    h_fg_pr = (h_vap_pr - h_liq_pr)[mask_h]
    h_fg_cp = (h_vap_cp - h_liq_cp)[mask_h]

    if len(h_fg_pr) > 0:
        mse_hfg = np.mean((h_fg_pr - h_fg_cp)**2)
        rmse_hfg = np.sqrt(mse_hfg)
        mae_hfg = np.mean(np.abs(h_fg_pr - h_fg_cp))
        non_zero_mask_hfg = h_fg_cp != 0
        mape_hfg = np.mean(np.abs((h_fg_pr[non_zero_mask_hfg] - h_fg_cp[non_zero_mask_hfg]) / h_fg_cp[non_zero_mask_hfg])) * 100
        max_abs_err_hfg = np.max(np.abs(h_fg_pr - h_fg_cp))
        max_ape_hfg = np.max(np.abs((h_fg_pr[non_zero_mask_hfg] - h_fg_cp[non_zero_mask_hfg]) / h_fg_cp[non_zero_mask_hfg])) * 100

        print("\nLatent Heat of Vaporization (h_fg = h_vap - h_liq):")
        print(f"  Mean Squared Error (MSE):     {mse_hfg:.4e} (J/mol)^2")
        print(f"  Root Mean Squared Error (RMSE): {rmse_hfg/1000:.4f} kJ/mol")
        print(f"  Mean Absolute Error (MAE):      {mae_hfg/1000:.4f} kJ/mol")
        print(f"  Mean Abs Percentage Err (MAPE): {mape_hfg:.2f}%")
        print(f"  Max Absolute Error:           {max_abs_err_hfg/1000:.4f} kJ/mol")
        print(f"  Max Abs Percentage Error:     {max_ape_hfg:.2f}%")
        print(f"  (Compared {len(h_fg_pr)} valid points)")
    else:
        print("\nLatent Heat of Vaporization (h_fg): No valid points for comparison.")

    # --- 3. Entropy of Vaporization (s_fg) ---
    mask_s = np.isfinite(s_liq_pr) & np.isfinite(s_vap_pr) & np.isfinite(s_liq_cp) & np.isfinite(s_vap_cp)
    s_fg_pr = (s_vap_pr - s_liq_pr)[mask_s]
    s_fg_cp = (s_vap_cp - s_liq_cp)[mask_s]

    if len(s_fg_pr) > 0:
        mse_sfg = np.mean((s_fg_pr - s_fg_cp)**2)
        rmse_sfg = np.sqrt(mse_sfg)
        mae_sfg = np.mean(np.abs(s_fg_pr - s_fg_cp))
        non_zero_mask_sfg = s_fg_cp != 0
        mape_sfg = np.mean(np.abs((s_fg_pr[non_zero_mask_sfg] - s_fg_cp[non_zero_mask_sfg]) / s_fg_cp[non_zero_mask_sfg])) * 100
        max_abs_err_sfg = np.max(np.abs(s_fg_pr - s_fg_cp))
        max_ape_sfg = np.max(np.abs((s_fg_pr[non_zero_mask_sfg] - s_fg_cp[non_zero_mask_sfg]) / s_fg_cp[non_zero_mask_sfg])) * 100

        print("\nEntropy of Vaporization (s_fg = s_vap - s_liq):")
        print(f"  Mean Squared Error (MSE):     {mse_sfg:.4e} (J/mol-K)^2")
        print(f"  Root Mean Squared Error (RMSE): {rmse_sfg:.4f} J/mol-K")
        print(f"  Mean Absolute Error (MAE):      {mae_sfg:.4f} J/mol-K")
        print(f"  Mean Abs Percentage Err (MAPE): {mape_sfg:.2f}%")
        print(f"  Max Absolute Error:           {max_abs_err_sfg:.4f} J/mol-K")
        print(f"  Max Abs Percentage Error:     {max_ape_sfg:.2f}%")
        print(f"  (Compared {len(s_fg_pr)} valid points)")
    else:
        print("\nEntropy of Vaporization (s_fg): No valid points for comparison.")

    print("--- End Error Statistics ---")
    
def calculate_reference_offsets(param_dict: dict) -> tuple[float, float]:
    """
    Calculates enthalpy and entropy offsets needed to align the PR+NASA model
    (using its absolute H°/S° ideal gas basis) with the standard IIR reference
    state convention used by CoolProp (H=200 kJ/kg, S=1 kJ/kg-K for sat liq @ 0 C).

    Args:
        param_dict: Dictionary containing fluid parameters including:
                    'MM': Molar mass (kg/mol)
                    'Tc', 'Pc', 'omega': Critical parameters and acentric factor
                    'nasa_coeffs_low', 'nasa_coeffs_high': NASA coefficients
                    'nasa_T_params': (Tmin, Tmid, Tmax) for NASA polynomials
                    # 'T_ref_ideal', 'P_ref_ideal', 'h_ref_ideal', 's_ref_ideal' are NOT needed here anymore

    Returns:
        tuple: (h_offset, s_offset) offsets in (J/mol, J/mol-K).
               Returns (0.0, 0.0) if the calculation fails.
    """
    #print("Calculating reference state offset to match IIR standard (Sat Liq @ 0 C)...")
    h_offset = 0.0  # Default if calculation fails
    s_offset = 0.0  # Default if calculation fails
    MM = param_dict.get('MM') # Use .get for safety
    if MM is None:
        print("ERROR: Molar mass 'MM' missing from param_dict.")
        return h_offset, s_offset

    try:
        # --- Define IIR Target State ---
        T_IIR_ref = 273.15 # 0 C
        h_IIR_target_mass = 200000.0 # J/kg
        s_IIR_target_mass = 1000
        h_IIR_target_molar = h_IIR_target_mass * MM # J/mol
        s_IIR_target_molar = s_IIR_target_mass * MM # J/mol-K
        P_STD_NASA = 101325.0 # Standard pressure for NASA coeffs (usually 1 atm)

        # --- Calculate PR+NASA prediction at IIR reference state condition ---
        # 1. Find Psat at T_IIR_ref using PR model
        #print(f"  Calculating Psat at T={T_IIR_ref} K...")
        P_sat_at_IIR_ref = calculate_psat_pr(T_IIR_ref, param_dict['Tc'], param_dict['Pc'], param_dict['omega'])
        if np.isnan(P_sat_at_IIR_ref) or P_sat_at_IIR_ref <= 0:
            raise ValueError(f"Could not calculate valid PR Psat at T={T_IIR_ref} K")
        #print(f"  Calculated Psat = {P_sat_at_IIR_ref / 1e5:.4f} bar")

        # 2. Get EOS params at T_IIR_ref
        eos_params_iir = calculate_pr_eos_params(T_IIR_ref, param_dict['Tc'], param_dict['Pc'], param_dict['omega'])
        a_iir, b_iir, da_dT_iir = eos_params_iir['a'], eos_params_iir['b'], eos_params_iir['da_dT']

        # 3. Get Z_liq at (T_IIR_ref, P_sat_at_IIR_ref)
        #print(f"  Solving for Z_liq, Z_vap at T={T_IIR_ref} K, P={P_sat_at_IIR_ref / 1e5:.4f} bar...")
        # Ensure this function exists and returns Z_liq, Z_vap
        Z_liq_iir, Z_vap_iir = solve_pr_eos_Z_liq_vap(T_IIR_ref, P_sat_at_IIR_ref, a_iir, b_iir)
        if np.isnan(Z_liq_iir):
             raise ValueError(f"Could not calculate PR Z_liq at T={T_IIR_ref} K, P={P_sat_at_IIR_ref/1e5:.3f} bar")
        #print(f"  Found Z_liq = {Z_liq_iir:.5f}, Z_vap = {Z_vap_iir:.5f}")

        # 4. Calculate absolute ideal gas H and S at IIR ref T/P
        Tmin, Tmid, Tmax = param_dict['nasa_T_params']
        #print(f"  Calculating ideal gas H°({T_IIR_ref} K)...")
        h_ig_iir = calculate_absolute_hig(T=T_IIR_ref,
                                          coeffs_low=param_dict['nasa_coeffs_low'],
                                          coeffs_high=param_dict['nasa_coeffs_high'],
                                          Tmid=Tmid, Tmin=Tmin, Tmax=Tmax)

        #print(f"  Calculating ideal gas s_ig({T_IIR_ref} K, {P_sat_at_IIR_ref/1e5:.4f} bar)...")
        # Use the corrected ideal gas entropy function
        # Pass P_std explicitly if it might differ from the default in the function
        s_ig_iir = calculate_absolute_sig(P=P_sat_at_IIR_ref, T=T_IIR_ref,
                                               coeffs_low=param_dict['nasa_coeffs_low'],
                                               coeffs_high=param_dict['nasa_coeffs_high'],
                                               Tmid=Tmid, Tmin=Tmin, Tmax=Tmax,
                                               P_std=P_STD_NASA)
        #print(f"  h_ig_iir = {h_ig_iir:.2f} J/mol")
        #print(f"  s_ig_iir = {s_ig_iir:.3f} J/mol-K")

        # 5. Calculate liquid departure functions at IIR ref state
        #print(f"  Calculating departure functions for liquid state...")
        departure_liq_iir = calculate_departure_functions(T_IIR_ref, P_sat_at_IIR_ref, Z_liq_iir, a_iir, b_iir, da_dT_iir)
        h_dep_liq_iir = departure_liq_iir['h_dep']
        s_dep_liq_iir = departure_liq_iir['s_dep']
        #print(f"  h_dep_liq = {h_dep_liq_iir:.2f} J/mol")
        #print(f"  s_dep_liq = {s_dep_liq_iir:.3f} J/mol-K")

        # 6. Calculate the PR+NASA absolute value (relative to elements) for Sat Liq @ 0 C
        h_pr_absolute_iir_ref_pt = h_ig_iir + h_dep_liq_iir
        s_pr_absolute_iir_ref_pt = s_ig_iir + s_dep_liq_iir
        #print(f"  Model H at IIR state = {h_pr_absolute_iir_ref_pt:.2f} J/mol")
        #print(f"  Model S at IIR state = {s_pr_absolute_iir_ref_pt:.3f} J/mol-K")

        # Check if calculation yielded valid numbers
        if not np.isfinite(h_pr_absolute_iir_ref_pt) or not np.isfinite(s_pr_absolute_iir_ref_pt):
             raise ValueError("PR+NASA calculation returned NaN at IIR reference point condition.")

        # 7. Calculate the offsets: Target = Model_Absolute + Offset => Offset = Target - Model_Absolute
        h_offset = h_IIR_target_molar - h_pr_absolute_iir_ref_pt
        s_offset = s_IIR_target_molar - s_pr_absolute_iir_ref_pt
        """""
        print("-" * 40)
        print(f"Reference state offset calculated successfully:")
        print(f"  Target H (IIR): {h_IIR_target_molar:.2f} J/mol")
        print(f"  Target S (IIR): {s_IIR_target_molar:.3f} J/mol-K")
        print(f"  Model H @ IIR : {h_pr_absolute_iir_ref_pt:.2f} J/mol")
        print(f"  Model S @ IIR : {s_pr_absolute_iir_ref_pt:.3f} J/mol-K")
        print(f"  => h_offset = {h_offset:.3f} J/mol")
        print(f"  => s_offset = {s_offset:.3f} J/mol-K")
        print("-" * 40)
        """
    except NameError as e:
         print(f"ERROR calculating reference state offset: Missing function definition - {e}")
         print("Ensure calculate_psat_pr and solve_pr_eos_Z_liq_vap are defined.")
         h_offset = 0.0
         s_offset = 0.0
    except Exception as e:
        print(f"ERROR calculating reference state offset: {e}")
        print("WARNING: Using offsets = 0.0. Results will not match CoolProp IIR reference.")
        traceback.print_exc() # Print detailed traceback during development
        h_offset = 0.0 # Ensure return default on error
        s_offset = 0.0 # Ensure return default on error

    return h_offset, s_offset
    
# --- Main execution block ---
if __name__ == "__main__":
    
    """
    Main execution script for calculating and plotting the saturation dome
    of a specified fluid (e.g., R134a).

    This script performs the following steps:
    1. Defines fluid properties, including critical parameters (obtained from
       CoolProp) and NASA polynomial coefficients for ideal gas calculations.
    2. Calculates enthalpy and entropy offsets required to align the custom
       Peng-Robinson (PR) + NASA polynomial model with the IIR (International
       Institute of Refrigeration) reference state used by CoolProp
       (H=200 kJ/kg, S=1 kJ/kg-K for saturated liquid at 0°C).
    3. Calculates saturation properties (pressure, liquid/vapor enthalpy,
       liquid/vapor entropy) across a range of temperatures using both the
       custom PR+NASA model and CoolProp.
    4. Calculates and prints error statistics (MSE, RMSE, MAE, MAPE, etc.)
       comparing the PR+NASA model results against CoolProp data for
       saturation pressure, latent heat, and entropy of vaporization.
    5. Calculates critical point enthalpy for both models.
    6. Generates and displays a P-H (Pressure-Enthalpy) diagram showing the
       saturation domes from both the PR+NASA model and CoolProp, including
       their respective critical points.
    7. Saves the generated P-H diagram to a file.

    The script relies on functions defined within this file and imported from
    `departure.py` for EOS calculations, departure functions, and ideal gas
    property calculations.
    """
    
    # Example usage for R134a refrigerant
    # --- Fluid Properties (R134a from the enum_halocarb4 dataset) ---
    r134a_nasa_coeffs_low = np.array([
        3.75236, 0.0184337, 0.000178006, -5.45774e-7, 4.74212e-10, -115420, 11.4956
    ])
    r134a_nasa_coeffs_high = np.array([
        5.7534, 0.0362342, -0.0000244103, 7.81383e-9, -9.50813e-13, -115896, -0.189288
    ])
    r134a_nasa_T_params = (10, 408.885, 3000)  # Tmin, Tmid, Tmax (K)
    r134a_nasa_Cp_limits = (0.0, 0.0)  

    # Define substance properties using CoolProp for critical params
    fluid_name = 'R134a'  # Example fluid name (R134a)
    
    Tc = CP.PropsSI('Tcrit', fluid_name)
    Pc = CP.PropsSI('pcrit', fluid_name)
    omega = CP.PropsSI('acentric', fluid_name)
    T_triple = CP.PropsSI('Ttriple', fluid_name)
    P_triple = CP.PropsSI('ptriple', fluid_name)
    MM = CP.PropsSI('molar_mass', fluid_name)
    print(f'Fluid {fluid_name}: Tc={Tc:.2f}K, Pc={Pc/1e5:.2f}bar, omega={omega:.4f}, T_triple={T_triple:.2f}K, P_triple={P_triple/1e5:.2f}bar')

    # Define the reference state for the ideal gas calculation within our PR+NASA model
    T_ref_ideal = 298.15
    P_ref_ideal = 100000.0 # Pa (1 bar)
    h_ref_ideal = 0.0      # J/mol
    s_ref_ideal = 0.0      # J/mol-K (Entropy ref needed for s_ig calculation inside the main function)
    
    fluid_props = {
        'name': fluid_name, 'Tc': Tc, 'Pc': Pc, 'omega': omega,
        'nasa_coeffs_low': r134a_nasa_coeffs_low,
        'nasa_coeffs_high': r134a_nasa_coeffs_high,
        'nasa_T_params': r134a_nasa_T_params,
        'nasa_Cp_limits': r134a_nasa_Cp_limits,
        'MM': MM, # Molar mass (g/mol)
        'T_ref_ideal': T_ref_ideal, 
        'P_ref_ideal': P_ref_ideal,
        'h_ref_ideal': h_ref_ideal,
        's_ref_ideal': s_ref_ideal,
    }
    
    h_offset, s_offset = calculate_reference_offsets(fluid_props)
    fluid_props['h_offset'] = h_offset
    fluid_props['s_offset'] = s_offset
    print(f"Reference state offsets: h_offset={h_offset:.3f} J/mol, s_offset={s_offset:.3f} J/mol-K")
    
    results = calculate_saturation_dome(
        Tc, Pc, omega, T_triple, fluid_name, fluid_props, h_offset, s_offset
    )
    (pressures_sat_pr, h_liq_pr, h_vap_pr, pressures_sat_cp, h_liq_cp, 
            h_vap_cp, s_liq_pr, s_vap_pr, v_vap_pr, s_liq_cp, s_vap_cp, v_vap_cp, temps) = results
    
    # Print samples of BOTH calculated volumes to verify
    valid_volumes_pr = v_vap_pr[~np.isnan(v_vap_pr)]
    if len(valid_volumes_pr) > 0:
        print("\nCalculation Successful. Sample of PR+NASA saturated vapor volumes:")
        print(f"  Molar Volumes (m³/mol): {valid_volumes_pr[:5]}")
    else:
        print("\nWarning: No valid PR+NASA vapor volumes were calculated.")

    valid_volumes_cp = v_vap_cp[~np.isnan(v_vap_cp)]
    if len(valid_volumes_cp) > 0:
        print("\nSample of CoolProp saturated vapor volumes:")
        print(f"  Molar Volumes (m³/mol): {valid_volumes_cp[:5]}")
    else:
        print("\nWarning: No valid CoolProp vapor volumes were calculated.")
        
    # --- Calculate and Print Error Statistics ---
    # Call the new function with the results
    calculate_dome_error_stats(
        pressures_sat_pr, h_liq_pr, h_vap_pr, s_liq_pr, s_vap_pr,
        pressures_sat_cp, h_liq_cp, h_vap_cp, s_liq_cp, s_vap_cp,
        label=f"PR+NASA vs CoolProp for {fluid_name}"
    )
    # --- Critical Point (Enthalpy) ---
    
    # CoolProp
    Hc_cp = CP.PropsSI('Hmolar', 'T', Tc, 'P', Pc, fluid_name) # J/mol

    # PR+NASA Critical Point
    crit_results_pr = calculate_real_fluid_properties(
        T=Tc, P=Pc,
        Tc=fluid_props['Tc'], Pc=fluid_props['Pc'], omega=fluid_props['omega'],
        nasa_coeffs_low=fluid_props['nasa_coeffs_low'],
        nasa_coeffs_high=fluid_props['nasa_coeffs_high'],
        nasa_T_params=fluid_props['nasa_T_params'],
        h_offset=h_offset, s_offset=s_offset,
    )
    Hc_pr = crit_results_pr['h'] # J/mol

    # --- Plotting ---
    plt.figure(figsize=(10, 8))

    # Filter NaNs and prepare plot data (convert H to kJ/mol)
    mask_pr = np.isfinite(h_liq_pr) & np.isfinite(h_vap_pr) & np.isfinite(pressures_sat_pr)
    pressures_pr_plot = pressures_sat_pr[mask_pr]
    h_liq_pr_plot = h_liq_pr[mask_pr] / MM / 1000
    h_vap_pr_plot = h_vap_pr[mask_pr] / MM / 1000

    mask_cp = np.isfinite(h_liq_cp) & np.isfinite(h_vap_cp) & np.isfinite(pressures_sat_cp)
    pressures_cp_plot = pressures_sat_cp[mask_cp]
    h_liq_cp_plot = h_liq_cp[mask_cp] / MM /1000
    h_vap_cp_plot = h_vap_cp[mask_cp] / MM / 1000

    Hc_pr_plot = Hc_pr / MM / 1000 if not np.isnan(Hc_pr) else np.nan
    Hc_cp_plot = Hc_cp / MM / 1000 if not np.isnan(Hc_cp) else np.nan

    # Plot PR+NASA Dome (using PR P_sat values)
    if len(pressures_pr_plot) > 0:
        h_dome_pr = np.concatenate((h_liq_pr_plot, [Hc_pr_plot] if not np.isnan(Hc_pr_plot) else [], h_vap_pr_plot[::-1]))
        p_dome_pr = np.concatenate((pressures_pr_plot, [Pc] if not np.isnan(Hc_pr_plot) else [], pressures_pr_plot[::-1]))
        final_mask_pr = np.isfinite(h_dome_pr) & np.isfinite(p_dome_pr)
        plt.plot(h_dome_pr[final_mask_pr], p_dome_pr[final_mask_pr], 'r-', linewidth=1.5, label=f'PR+NASA (PR P_sat) ({fluid_name})') # Label updated
        if not np.isnan(Hc_pr_plot):
             plt.plot(Hc_pr_plot, Pc, 'ro', markersize=7, label='PR+NASA Crit Pt')

    # Plot CoolProp Dome (using CP P_sat values)
    if len(pressures_cp_plot) > 0:
        h_dome_cp = np.concatenate((h_liq_cp_plot, [Hc_cp_plot] if not np.isnan(Hc_cp_plot) else [], h_vap_cp_plot[::-1]))
        p_dome_cp = np.concatenate((pressures_cp_plot, [Pc] if not np.isnan(Hc_cp_plot) else [], pressures_cp_plot[::-1]))
        final_mask_cp = np.isfinite(h_dome_cp) & np.isfinite(p_dome_cp)
        plt.plot(h_dome_cp[final_mask_cp], p_dome_cp[final_mask_cp], 'b--', linewidth=1.5, label=f'CoolProp ({fluid_name})')
        if not np.isnan(Hc_cp_plot):
             plt.plot(Hc_cp_plot, Pc, 'bo', fillstyle='none', markersize=7, label='CoolProp Crit Pt')


    # Plot settings
    plt.xlabel('Enthalpy (kJ/kg)')
    plt.ylabel('Pressure (Pa)')
    plt.yscale('log')
    plt.title(f'Saturation Dome Comparison: P-H Diagram for {fluid_name} (PR P_sat vs CoolProp)') # Title updated
    plt.legend(loc='best')
    plt.grid(True, which='both', linestyle=':', linewidth=0.5)
    # Adjust limits (optional)
    min_p_plot = np.nanmin(np.concatenate((pressures_pr_plot, pressures_cp_plot))) if len(pressures_pr_plot)>0 or len(pressures_cp_plot)>0 else 1e4
    plt.ylim(bottom=max(min_p_plot * 0.8, 1e4), top = Pc * 1.5)


    plt.show()
    save_dir = 'output/dome_simulation'
    os.makedirs(save_dir, exist_ok=True)  # Create directory if it doesn't exist
    save_dir = os.path.join(save_dir, f'{fluid_name}_dome_simulation.png')
    plt.savefig(save_dir, dpi=300, bbox_inches='tight')
    print("Plot displayed.")