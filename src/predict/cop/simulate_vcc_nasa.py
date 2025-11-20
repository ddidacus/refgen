import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import CoolProp.CoolProp as CP
from scipy.optimize import root_scalar
from scipy.interpolate import interp1d

from departure import (
    calculate_real_fluid_properties,
)
# Functions for calculating the PR+NASA dome and Psat
from calculate_saturation_dome import (
    calculate_saturation_dome_pr,
    calculate_reference_offsets
)

# --- PR+NASA VCC Calculation ---

# Function to find T from P, s using PR+NASA (needed for state 2)
def find_T_from_Ps_pr_nasa(P_target, s_target, T_guess, params):
    """Finds the temperature (K) for a given pressure (Pa) and molar entropy
    (J/mol-K) using the Peng-Robinson (PR) + NASA polynomial model.

    This function employs a root-finding algorithm (`scipy.optimize.root_scalar`)
    on an objective function (`objective_s`). The objective function calculates
    the entropy at a trial temperature and the target pressure using the
    `calculate_real_fluid_properties` function (which implements the PR+NASA model)
    and aims to match it with `s_target`.

    Args:
        P_target (float): The target pressure in Pascals (Pa).
        s_target (float): The target molar entropy in J/mol-K.
        T_guess (float): An initial guess for the temperature in Kelvin (K).
        params (dict): A dictionary containing fluid parameters required by
                       `calculate_real_fluid_properties`. This includes:
                       'Tc', 'Pc', 'omega', 'nasa_coeffs_low',
                       'nasa_coeffs_high', 'nasa_T_params', 'h_offset', 's_offset'.

    Returns:
        float: The calculated temperature in Kelvin (K) if the solver converges
               to a physically reasonable positive temperature. Otherwise, np.nan.
    """

    def objective_s(T_trial, P, s_goal, p_dict):
        if T_trial <= 0: return 1e10 # Invalid temperature
        props = calculate_real_fluid_properties(
            T=T_trial, P=P,
            Tc=p_dict['Tc'], Pc=p_dict['Pc'], omega=p_dict['omega'],
            nasa_coeffs_low=p_dict['nasa_coeffs_low'],
            nasa_coeffs_high=p_dict['nasa_coeffs_high'],
            nasa_T_params=p_dict['nasa_T_params'],
            h_offset=p_dict['h_offset'], s_offset=p_dict['s_offset']
        )
        s_calc = props['s'] # J/mol-K
        if np.isnan(s_calc): return 1e10 # Penalize if calc failed
        return s_calc - s_goal

    # Use a solver like secant or brentq if bracket known
    sol = root_scalar(objective_s, args=(P_target, s_target, params),
                        method='secant', x0=T_guess, # Start guess needed
                        xtol=1e-4, rtol=1e-4, maxiter=100) # Tolerance on T
    if sol.converged:
        T_found = sol.root
        # Add checks: T must be positive and below Tcrit? Maybe not strictly needed
        if T_found > 0:
                return T_found
    # print(f"Warning: T solver from P,s failed. Flag: {sol.flag}")
    return np.nan

def calculate_cycle_coolprop_temp(t_evap_k, t_cond_k, refrigerant):
    """Calculates VCC state points, COP, and volumetric cooling capacity (Q_vol)
    using CoolProp.

    Args:
        t_evap_k (float): Evaporator temperature in Kelvin (K).
        t_cond_k (float): Condenser temperature in Kelvin (K).
        refrigerant (str): The name of the refrigerant.

    Returns:
        tuple: A tuple containing:
            - h_cycle_plot (np.ndarray | None): Enthalpy values (kJ/kg).
            - p_cycle_plot (np.ndarray | None): Pressure values (MPa).
            - cop (float): The Coefficient of Performance.
            - q_vol (float): The volumetric cooling capacity (MJ/m³).
    """
    
    state_points_h = {}
    state_points_s = {}
    state_points_p = {}
    cop = np.nan
    q_vol = np.nan # Initialize Q_vol
    h_cycle_plot = None
    p_cycle_plot = None

    if t_evap_k >= t_cond_k: 
        return h_cycle_plot, p_cycle_plot, cop, q_vol

    try:
        # Calculate saturation pressures
        p_evap_pa = CP.PropsSI('P', 'T', t_evap_k, 'Q', 1, refrigerant)
        p_cond_pa = CP.PropsSI('P', 'T', t_cond_k, 'Q', 0, refrigerant)
        
        # State 1: Saturated vapor @ T_evap
        state_points_h[1] = CP.PropsSI('Hmass', 'T', t_evap_k, 'Q', 1, refrigerant) # J/kg
        state_points_s[1] = CP.PropsSI('Smass', 'T', t_evap_k, 'Q', 1, refrigerant) # J/kg-K
        state_points_p[1] = p_evap_pa
        rho_1 = CP.PropsSI('Dmass', 'T', t_evap_k, 'Q', 1, refrigerant) # kg/m^3
        v_1 = 1.0 / rho_1 if rho_1 > 0 else np.nan

        # State 2: Isentropic compression
        state_points_s[2] = state_points_s[1]
        state_points_h[2] = CP.PropsSI('Hmass', 'P', p_cond_pa, 'Smass', state_points_s[2], refrigerant)
        state_points_p[2] = p_cond_pa

        # State 3: Saturated liquid @ T_cond
        state_points_h[3] = CP.PropsSI('Hmass', 'T', t_cond_k, 'Q', 0, refrigerant)
        state_points_p[3] = p_cond_pa

        # State 4: Isenthalpic expansion
        state_points_h[4] = state_points_h[3]
        state_points_p[4] = p_evap_pa

        # COP and Q_vol
        w_c = state_points_h[2] - state_points_h[1]
        q_e = state_points_h[1] - state_points_h[4] # Refrigerating effect in J/kg
        if w_c > 1e-3 and q_e > 0:
            cop = q_e / w_c
            if not np.isnan(v_1):
                q_vol = (q_e / v_1) / 1e6 # Convert from J/m³ to MJ/m³

        # Prepare for plotting
        h_cycle_plot = np.array([state_points_h[i] for i in [1, 2, 3, 4, 1]]) / 1000
        p_cycle_plot = np.array([state_points_p[i] for i in [1, 2, 3, 4, 1]]) / 1e6

    except Exception as e:
        print(f"CoolProp calculation failed: {e}")
        return None, None, np.nan, np.nan

    return h_cycle_plot, p_cycle_plot, cop, q_vol

def calculate_saturation_pressures_pr(t_evap_k, t_cond_k,dome_data_pr):
    """Calculates saturation pressures at the given temperatures using the PR+NASA model.
    """
    if t_evap_k >= t_cond_k:
        return None, None

    # Unpack pre-calculated dome data for interpolation
    T_sat_pr = dome_data_pr['temps']     # K
    P_pr = dome_data_pr['pressures_sat_pr'] # Pa
    hL_pr_mol = dome_data_pr['h_liq_pr'] # J/mol
    hV_pr_mol = dome_data_pr['h_vap_pr'] # J/mol
    sL_pr_mol = dome_data_pr['s_liq_pr'] # J/mol-K
    sV_pr_mol = dome_data_pr['s_vap_pr'] # J/mol-K

    # Create interpolation functions T -> Property
    # Filter out NaNs and sort by temperature
    valid_mask = (np.isfinite(T_sat_pr) & np.isfinite(P_pr) & 
                  np.isfinite(hL_pr_mol) & np.isfinite(hV_pr_mol) &
                  np.isfinite(sL_pr_mol) & np.isfinite(sV_pr_mol))
    
    if np.sum(valid_mask) < 2:
        print("Insufficient valid dome data for interpolation")
        return None, None
    
    T_valid = T_sat_pr[valid_mask]
    P_valid = P_pr[valid_mask]
    
    # Sort by temperature for interpolation
    sort_idx = np.argsort(T_valid)
    T_sorted = T_valid[sort_idx]
    P_sorted = P_valid[sort_idx]

    # Check if temperatures are within the calculated dome range
    if t_evap_k < T_sorted[0] or t_cond_k > T_sorted[-1]:
        print(f"Warning: Operating temperatures outside PR dome range: T_evap={t_evap_k:.1f}K, T_cond={t_cond_k:.1f}K")
        print(f"Available range: {T_sorted[0]:.1f}K to {T_sorted[-1]:.1f}K")
        return None, None

    try:
        # Create interpolation functions
        interp_P_evap = interp1d(T_sorted, P_sorted, kind='linear', fill_value="extrapolate")
        interp_P_cond = interp1d(T_sorted, P_sorted, kind='linear', fill_value="extrapolate")

        # Calculate saturation pressures at the given temperatures
        p_evap_pa = float(interp_P_evap(t_evap_k))
        p_cond_pa = float(interp_P_cond(t_cond_k))
        #print(f"Calculated pressures: P_evap={p_evap_pa/1e6} MPa, P_cond={p_cond_pa/1e6} MPa")
        return p_evap_pa, p_cond_pa
    except Exception as e:
        print(f"PR+NASA calculation failed: {e}")
        return None, None


def calculate_cycle_pr_nasa_temp(t_evap_k, t_cond_k, params, dome_data_pr):
    """Calculates Vapor Compression Cycle (VCC) state points and COP using a
    custom Peng-Robinson (PR) + NASA polynomial model with fixed evaporator 
    and condenser temperatures.

    Args:
        t_evap_k (float): Evaporator temperature in Kelvin (K).
        t_cond_k (float): Condenser temperature in Kelvin (K).
        params (dict): Dictionary of fluid properties for the PR+NASA model.
        dome_data_pr (dict): Dictionary containing pre-calculated PR+NASA
                           saturation dome data.

    Returns:
        tuple: Same as calculate_cycle_pr_nasa but based on temperatures.
    """
    state_points_h_mol = {} # J/mol
    state_points_s_mol = {} # J/mol-K
    state_points_v_mol = {} # m^3/mol
    state_points_p = {} # Pa
    cop = np.nan
    q_vol = np.nan
    h_cycle_plot = None
    p_cycle_plot = None
    mm = params['MM']

    if t_evap_k >= t_cond_k:
        return h_cycle_plot, p_cycle_plot, cop, q_vol

    # Unpack pre-calculated dome data for interpolation
    T_sat_pr = dome_data_pr['temps']     # K
    P_pr = dome_data_pr['pressures_sat_pr'] # Pa
    hL_pr_mol = dome_data_pr['h_liq_pr'] # J/mol
    hV_pr_mol = dome_data_pr['h_vap_pr'] # J/mol
    sL_pr_mol = dome_data_pr['s_liq_pr'] # J/mol-K
    sV_pr_mol = dome_data_pr['s_vap_pr'] # J/mol-K
    vV_pr_mol = dome_data_pr['v_vap_pr'] # m^3/mol

    # Create interpolation functions T -> Property
    # Filter out NaNs and sort by temperature
    valid_mask = (np.isfinite(T_sat_pr) & np.isfinite(P_pr) & 
                  np.isfinite(hL_pr_mol) & np.isfinite(hV_pr_mol) &
                  np.isfinite(sL_pr_mol) & np.isfinite(sV_pr_mol) &
                  np.isfinite(vV_pr_mol))
    
    if np.sum(valid_mask) < 2:
        print("Insufficient valid dome data for interpolation")
        return h_cycle_plot, p_cycle_plot, cop, q_vol
    
    T_valid = T_sat_pr[valid_mask]
    P_valid = P_pr[valid_mask]
    hL_valid = hL_pr_mol[valid_mask]
    hV_valid = hV_pr_mol[valid_mask]
    sL_valid = sL_pr_mol[valid_mask]
    sV_valid = sV_pr_mol[valid_mask]
    vV_valid = vV_pr_mol[valid_mask]
    # Sort by temperature for interpolation
    sort_idx = np.argsort(T_valid)
    T_sorted = T_valid[sort_idx]
    P_sorted = P_valid[sort_idx]
    hL_sorted = hL_valid[sort_idx]
    hV_sorted = hV_valid[sort_idx]
    sL_sorted = sL_valid[sort_idx]
    sV_sorted = sV_valid[sort_idx]
    vV_sorted = vV_valid[sort_idx]
    
    # Check if temperatures are within the calculated dome range
    if t_evap_k < T_sorted[0] or t_cond_k > T_sorted[-1]:
        print(f"Warning: Operating temperatures outside PR dome range: T_evap={t_evap_k:.1f}K, T_cond={t_cond_k:.1f}K")
        print(f"Available range: {T_sorted[0]:.1f}K to {T_sorted[-1]:.1f}K")
        return h_cycle_plot, p_cycle_plot, cop, q_vol

    try:
        # Create interpolation functions
        interp_P_evap = interp1d(T_sorted, P_sorted, kind='linear', fill_value="extrapolate")
        interp_P_cond = interp1d(T_sorted, P_sorted, kind='linear', fill_value="extrapolate")
        interp_hV = interp1d(T_sorted, hV_sorted, kind='linear', fill_value="extrapolate")
        interp_sV = interp1d(T_sorted, sV_sorted, kind='linear', fill_value="extrapolate")
        interp_hL = interp1d(T_sorted, hL_sorted, kind='linear', fill_value="extrapolate")
        interp_vV = interp1d(T_sorted, vV_sorted, kind='linear', fill_value="extrapolate")

        # Calculate saturation pressures at the given temperatures
        p_evap_pa = float(interp_P_evap(t_evap_k))
        p_cond_pa = float(interp_P_cond(t_cond_k))
        #print(f"Calculated pressures: P_evap={p_evap_pa/1e6} MPa, P_cond={p_cond_pa/1e6} MPa")
        
        # Add basic pressure validity checks
        

        P_MIN_THRESHOLD = 1e-5 * 1e6 # Pa
        
        if p_evap_pa < P_MIN_THRESHOLD :
            #print(f'Pressures too low: P_evap={p_evap_pa/1000} kPa, P_cond={p_cond_pa/1000} kPa')
            return h_cycle_plot, p_cycle_plot, cop, q_vol
            
            
        if p_evap_pa >= p_cond_pa:
            print(f"Warning: p_evap ({p_evap_pa/1e6:.3f} MPa) >= p_cond ({p_cond_pa/1e6:.3f} MPa)")
            return h_cycle_plot, p_cycle_plot, cop

        # State 1: Saturated vapor @ T_evap
        state_points_h_mol[1] = float(interp_hV(t_evap_k))
        state_points_s_mol[1] = float(interp_sV(t_evap_k))
        state_points_p[1] = p_evap_pa
        state_points_v_mol[1] = float(interp_vV(t_evap_k))
        
        # State 3: Saturated liquid @ T_cond
        state_points_h_mol[3] = float(interp_hL(t_cond_k))
        state_points_p[3] = p_cond_pa

        # State 4: Isenthalpic expansion
        state_points_h_mol[4] = state_points_h_mol[3]
        state_points_p[4] = p_evap_pa

        # State 2: Isentropic compression @ P_cond
        state_points_s_mol[2] = state_points_s_mol[1]
        state_points_p[2] = p_cond_pa
        
        # Find T2 using P2=p_cond, S2=s1
        T2_guess = max(t_evap_k, t_cond_k) + 20 # Start guess 20K higher than both
        
        T2 = find_T_from_Ps_pr_nasa(p_cond_pa, state_points_s_mol[2], T2_guess, params)
        
        if np.isnan(T2):
            print("Failed to find T2 in isentropic compression")
            return h_cycle_plot, p_cycle_plot,cop, q_vol

        # Calculate H2 using T2, P2
        props_2 = calculate_real_fluid_properties(
            T=T2, P=p_cond_pa,
            Tc=params['Tc'], Pc=params['Pc'], omega=params['omega'],
            nasa_coeffs_low=params['nasa_coeffs_low'], 
            nasa_coeffs_high=params['nasa_coeffs_high'],
            nasa_T_params=params['nasa_T_params'],
            h_offset=params['h_offset'], s_offset=params['s_offset']
        )
        state_points_h_mol[2] = props_2['h'] # J/mol

        # COP Calculation (Molar basis)
        w_c_mol = state_points_h_mol[2] - state_points_h_mol[1]
        q_e_mol = state_points_h_mol[1] - state_points_h_mol[4]
        v_1_mol = state_points_v_mol[1]
        if w_c_mol > 1e-3 and q_e_mol > 0:
            cop = q_e_mol / w_c_mol
            if not np.isnan(v_1_mol):
                q_vol = (q_e_mol / v_1_mol ) / 1e6 # Convert J/m3 to MJ/m3

        # Prepare for plotting (convert J/mol to kJ/kg, Pa to MPa)
        h_cycle_plot = np.array([state_points_h_mol[i] / mm / 1000 for i in [1, 2, 3, 4, 1]]) # kJ/kg
        p_cycle_plot = np.array([state_points_p[i] for i in [1, 2, 3, 4, 1]]) / 1e6 # MPa

    except Exception as e:
        print(f"PR+NASA calculation failed: {e}")
        return None, None, np.nan, np.nan

    return h_cycle_plot, p_cycle_plot, cop, q_vol


def create_temperature_based_gui_update():
    """
    Modified update function for temperature-based sliders instead of pressure-based.
    This replaces the pressure sliders with temperature sliders.
    """
    
    def setup_temperature_sliders(fig, ax):
        """Setup temperature-based sliders for the interactive plot"""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider
        
        # Remove existing slider axes if they exist and create new ones
        axcolor = 'lightgoldenrodyellow'
        ax_cond_temp = plt.axes([0.25, 0.18, 0.60, 0.03], facecolor=axcolor)
        ax_evap_temp = plt.axes([0.25, 0.11, 0.60, 0.03], facecolor=axcolor)

        # Temperature ranges in Celsius for user convenience
        t_evap_min_c = -40  # Typical low-temp refrigeration
        t_evap_max_c = 10   # High-temp refrigeration/heat pump
        t_cond_min_c = 25   # Cool ambient
        t_cond_max_c = 60   # Hot ambient/high condensing temp
        
        # Initial values
        t_evap_init_c = -10  # Typical medium-temp refrigeration
        t_cond_init_c = 40   # Typical air-cooled condenser
        
        slider_cond_temp = Slider(
            ax=ax_cond_temp, 
            label='Condenser T (°C)', 
            valmin=t_cond_min_c, 
            valmax=t_cond_max_c, 
            valinit=t_cond_init_c, 
            valstep=1, 
            valfmt='%1.0f'
        )
        
        slider_evap_temp = Slider(
            ax=ax_evap_temp, 
            label='Evaporator T (°C)', 
            valmin=t_evap_min_c, 
            valmax=t_evap_max_c, 
            valinit=t_evap_init_c, 
            valstep=1, 
            valfmt='%1.0f'
        )
        
        return slider_evap_temp, slider_cond_temp
    
    def update_temperature_based(val, slider_evap_temp, slider_cond_temp, 
                                line_cp, line_pr, cop_text_cp, cop_text_pr, q_vol_text_cp, q_vol_text_pr,
                                refrigerant, params, dome_data_pr, fig):
        """Update function for temperature-based cycle calculation"""
        
        t_cond_new_c = slider_cond_temp.val
        t_evap_new_c = slider_evap_temp.val
        
        # Convert to Kelvin
        t_cond_new_k = t_cond_new_c + 273.15
        t_evap_new_k = t_evap_new_c + 273.15

        if t_evap_new_k >= t_cond_new_k * 0.99:  # Basic validity check
            cop_text_cp.set_text('COP CP = Invalid T')
            cop_text_pr.set_text('COP PR = Invalid T')
            line_cp.set_data([], [])
            line_pr.set_data([], [])
            fig.canvas.draw_idle()
            return

        # Recalculate CoolProp cycle
        h_cp_new, p_cp_new, cop_cp_new, q_vol_cp_new = calculate_cycle_coolprop_temp(
            t_evap_new_k, t_cond_new_k, refrigerant
        )
        if h_cp_new is not None:
            line_cp.set_data(h_cp_new, p_cp_new)
            cop_text_cp.set_text(f'COP CP = {cop_cp_new:.2f}')
            q_vol_text_cp.set_text(f'Q_vol CP = {q_vol_cp_new:.2f} MJ/m3')
        else:
            line_cp.set_data([], [])
            cop_text_cp.set_text('COP CP = Err')
            q_vol_text_cp.set_text('Q_vol CP = Err')

        # Recalculate PR+NASA cycle
        h_pr_new, p_pr_new, cop_pr_new, q_vol_pr_new = calculate_cycle_pr_nasa_temp(
            t_evap_new_k, t_cond_new_k, params, dome_data_pr
        )
        if h_pr_new is not None:
            line_pr.set_data(h_pr_new, p_pr_new)
            cop_text_pr.set_text(f'COP PR = {cop_pr_new:.2f}')
            q_vol_text_pr.set_text(f'Q_vol PR = {q_vol_pr_new:.2f} MJ/m3')
        else:
            line_pr.set_data([], [])
            cop_text_pr.set_text('COP PR = Err')
            q_vol_text_pr.set_text('Q_vol PR = Err')

        fig.canvas.draw_idle()
    
    return setup_temperature_sliders, update_temperature_based


# --- Main Execution Block ---
if __name__ == "__main__":
    
    """
    Main script to simulate and visualize a Vapor Compression Cycle (VCC)
    on a Pressure-Enthalpy (P-H) diagram.

    This script allows interactive comparison between VCC calculations performed
    using CoolProp and a custom Peng-Robinson + NASA polynomial (PR+NASA) model.
    Users can adjust evaporator and condenser pressures using sliders and observe
    the changes in the cycle plot and Coefficient of Performance (COP).

    Steps:
    1.  Define the refrigerant and retrieve its critical and triple point
        properties, and NASA coefficients.
    2.  Create a parameter dictionary (`param_dict`) for the PR+NASA model.
    3.  Calculate enthalpy and entropy offsets to align the PR+NASA model with
        a standard reference state (e.g., IIR, for comparison with CoolProp).
    4.  Pre-calculate the saturation dome data (P, H_liq, H_vap, S_liq, S_vap, T)
        using the PR+NASA model.
    5.  Set up a Matplotlib figure and axes for the P-H diagram.
    6.  Plot the saturation domes from both CoolProp (mass basis) and the
        PR+NASA model (converted to mass basis).
    7.  Plot the critical points for both models.
    8.  Calculate and plot an initial VCC for both models based on default
        evaporator and condenser pressures.
    9.  Display the COP for both initial cycles.
    10. Create Matplotlib sliders to control evaporator and condenser pressures.
    11. Define an `update` callback function that recalculates and redraws the
        VCCs and COPs when slider values change.
    12. Link the sliders to the `update` function.
    13. Display the interactive plot.
    """
    
    # --- Constants and Setup ---
    REFRIGERANT = 'R410A'

    Tcrit = CP.PropsSI('Tcrit', REFRIGERANT)
    Pcrit = CP.PropsSI('pcrit', REFRIGERANT)
    T_triple = CP.PropsSI('Ttriple', REFRIGERANT)
    P_triple = CP.PropsSI('ptriple', REFRIGERANT)
    MM = CP.PropsSI('molar_mass', REFRIGERANT) # Molar Mass in kg/mol
    Tmin_coolprop = CP.PropsSI('Tmin', REFRIGERANT) # Min T for CoolProp dome plot


    # Define R134a NASA coefficients and params (as used before)
    # Ensure these match the ones used inside ph_diagram_helpers if they aren't passed explicitly
    r134a_nasa_coeffs_low = np.array([
        3.75236, 0.0184337, 0.000178006, -5.45774e-7, 4.74212e-10, -115420, 11.4956
    ])
    r134a_nasa_coeffs_high = np.array([
        5.7534, 0.0362342, -0.0000244103, 7.81383e-9, -9.50813e-13, -115896, -0.189288
    ])
    r134a_nasa_T_params = (10, 408.885, 3000) # Tmin, Tmid, Tmax (K)

    # Store necessary parameters in a dict for passing around
    param_dict = {
        'Tc': Tcrit, 'Pc': Pcrit, 'omega': CP.PropsSI('acentric', REFRIGERANT),
        'nasa_coeffs_low': r134a_nasa_coeffs_low,
        'nasa_coeffs_high': r134a_nasa_coeffs_high,
        'nasa_T_params': r134a_nasa_T_params,
        'MM': MM
    }
    
    h_offset, s_offset = calculate_reference_offsets(param_dict)
    param_dict['h_offset'] = h_offset
    param_dict['s_offset'] = s_offset
    print(f"Reference state offsets: h_offset={h_offset:.3f} J/mol, s_offset={s_offset:.3f} J/mol-K")
    
    print("Pre-calculating saturation dome data...")

    results = calculate_saturation_dome_pr(
        param_dict['Tc'], param_dict['Pc'], param_dict['omega'], T_triple, param_dict, h_offset, s_offset
    )
    
    (pressures_sat_pr_pa, h_liq_pr_mol, h_vap_pr_mol, s_liq_pr_mol, s_vap_pr_mol, v_vap_pr_mol, temps) = results

    # Store PR dome results in a dictionary for easier passing
    dome_data_pr = {
        'pressures_sat_pr': pressures_sat_pr_pa,
        'h_liq_pr': h_liq_pr_mol, 'h_vap_pr': h_vap_pr_mol,
        's_liq_pr': s_liq_pr_mol, 's_vap_pr': s_vap_pr_mol,
        'temps': temps,
        'v_vap_pr': v_vap_pr_mol,
    }
    print("Dome calculation successful.")
        
    valid_p_mask = np.isfinite(pressures_sat_pr_pa)
    P_pr_for_limits = np.sort(pressures_sat_pr_pa[valid_p_mask])

    # --- Plotting Setup ---
    fig, ax = plt.subplots(figsize=(10, 8)) # Increased height slightly
    plt.subplots_adjust(left=0.1, bottom=0.35) # More space for 2 COP texts + sliders

    # Plot Saturation Domes (converting to kJ/kg and MPa)
    # CoolProp Dome (Mass Basis)
    T_vec_dome_cp = np.linspace(Tmin_coolprop, Tcrit * 0.999, 200)
    P_dome_cp = np.array([CP.PropsSI('P', 'T', t, 'Q', 0, REFRIGERANT) for t in T_vec_dome_cp])
    h_liq_dome_cp = np.array([CP.PropsSI('Hmass', 'T', t, 'Q', 0, REFRIGERANT) for t in T_vec_dome_cp]) # J/kg
    h_vap_dome_cp = np.array([CP.PropsSI('Hmass', 'T', t, 'Q', 1, REFRIGERANT) for t in T_vec_dome_cp]) # J/kg
    ax.plot(h_liq_dome_cp / 1000, P_dome_cp / 1e6, 'b--', lw=1.5, label=f'CoolProp Sat. Liq.')
    ax.plot(h_vap_dome_cp / 1000, P_dome_cp / 1e6, 'b--', lw=1.5, label=f'CoolProp Sat. Vap.')

    # PR+NASA Dome (Mass Basis)
    mask_pr_dome = np.isfinite(h_liq_pr_mol) & np.isfinite(h_vap_pr_mol) & np.isfinite(pressures_sat_pr_pa)
    h_liq_pr_kg = h_liq_pr_mol[mask_pr_dome] / MM / 1000 # kJ/kg
    h_vap_pr_kg = h_vap_pr_mol[mask_pr_dome] / MM / 1000 # kJ/kg
    p_pr_MPa = pressures_sat_pr_pa[mask_pr_dome] / 1e6  # MPa
    ax.plot(h_liq_pr_kg, p_pr_MPa, 'r-', lw=1.5, label=f'PR+NASA Sat. Liq.')
    ax.plot(h_vap_pr_kg, p_pr_MPa, 'r-', lw=1.5, label=f'PR+NASA Sat. Vap.')

    # Plot Critical Points
    Hc_cp_kg = CP.PropsSI('Hmass', 'T', Tcrit, 'P', Pcrit, REFRIGERANT) / 1000 # kJ/kg
    try: # Recalculate PR critical H on molar basis first
        crit_results_pr = calculate_real_fluid_properties(T=Tcrit, P=Pcrit, **param_dict) # Pass params needed
        Hc_pr_mol = crit_results_pr['h'] # J/mol
        Hc_pr_kg = Hc_pr_mol / MM / 1000 if not np.isnan(Hc_pr_mol) else np.nan # kJ/kg
    except Exception: Hc_pr_kg = np.nan
    if not np.isnan(Hc_cp_kg): ax.plot(Hc_cp_kg, Pcrit/1e6, 'bo', fillstyle='none', markersize=7, label='CoolProp Crit Pt')
    if not np.isnan(Hc_pr_kg): ax.plot(Hc_pr_kg, Pcrit/1e6, 'ro', markersize=7, label='PR+NASA Crit Pt')

    # --- Initial Cycle Plot ---
    t_evap_init_c = 10  # °C
    t_cond_init_c = 40   # °C
    t_evap_init_k = t_evap_init_c + 273.15
    t_cond_init_k = t_cond_init_c + 273.15

    h_cp_init, p_cp_init, cop_cp_init, q_vol_cp_init = calculate_cycle_coolprop_temp(t_evap_init_k, t_cond_init_k, REFRIGERANT)
    h_pr_init, p_pr_init, cop_pr_init, q_vol_pr_init = calculate_cycle_pr_nasa_temp(t_evap_init_k, t_cond_init_k, param_dict, dome_data_pr)

    # Plot initial cycles
    line_cp, = ax.plot(h_cp_init if h_cp_init is not None else [], p_cp_init if p_cp_init is not None else [], 'bv-', markersize=5, lw=1.5, label='VCC CoolProp')
    line_pr, = ax.plot(h_pr_init if h_pr_init is not None else [], p_pr_init if p_pr_init is not None else [], 'rs-', markersize=5, lw=1.5, label='VCC PR+NASA')

    # COP Texts
    cop_text_cp = ax.text(0.15, 0.92, f'COP CP = {cop_cp_init:.2f}' if not np.isnan(cop_cp_init) else 'COP CP = Err', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightblue', alpha=0.7))
    cop_text_pr = ax.text(0.15, 0.85, f'COP PR = {cop_pr_init:.2f}' if not np.isnan(cop_pr_init) else 'COP PR = Err', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightcoral', alpha=0.7))

    q_vol_text_cp = ax.text(0.65, 0.92, f'Q_vol CP = {q_vol_cp_init:.2f} MJ/m³', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightblue', alpha=0.7))
    q_vol_text_pr = ax.text(0.65, 0.85, f'Q_vol PR = {q_vol_pr_init:.2f} MJ/m³', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightcoral', alpha=0.7))

    # Plot Formatting
    ax.set_xlabel('Enthalpy (kJ/kg)', fontsize=12)
    ax.set_ylabel('Pressure (MPa)', fontsize=12)
    ax.set_title(f'{REFRIGERANT} VCC Comparison: PR+NASA vs CoolProp', fontsize=14)
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(min(p_pr_MPa[0], P_dome_cp[0]/1e6)*0.9 if len(p_pr_MPa)>0 and len(P_dome_cp)>0 else 0.1, Pcrit/1e6 * 1.2)

    # --- Sliders Setup ---
    setup_temperature_sliders, update_temperature_based = create_temperature_based_gui_update()
    slider_evap_temp, slider_cond_temp = setup_temperature_sliders(fig, ax)

    # Create a wrapper for the update function
    def update_wrapper(val):
        update_temperature_based(val, slider_evap_temp, slider_cond_temp, 
                            line_cp, line_pr, cop_text_cp, cop_text_pr, q_vol_text_cp, q_vol_text_pr,
                            REFRIGERANT, param_dict, dome_data_pr, fig)

    # Link sliders
    slider_cond_temp.on_changed(update_wrapper)
    slider_evap_temp.on_changed(update_wrapper)
    
    plt.tight_layout()
    output_filename = 'vcc_comparison_initial.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved as: {output_filename}")