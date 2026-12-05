"""
Computational Modelling and Thermodynamic Analysis of Waste Heat
Recovery in Data Centers Using an Organic Rankine Cycle.

This script implements a steady-state computational screening model
of a subcritical Organic Rankine Cycle (ORC) using R1233zd(E) to
evaluate the potential recovery of data-center waste heat.

References:
    The complete bibliography (References [1]–[22]) is provided in
    Bibliography.pdf.

    References cited in this script: [16], [17], [18], [19], [20], [21], [22].

    Individual reference numbers cited throughout this script
    correspond to the numbering used in the accompanying research paper.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import CoolProp.CoolProp as CP
except ImportError as exc:
    raise SystemExit(
        "CoolProp is required for real-fluid thermodynamic properties. "
        "Install dependencies with: python -m pip install -r requirements.txt"
    ) from exc


# ---------------------------------------------------------------------------
# USER-EDITABLE CASE SETTINGS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    n_samples: int = 2000
    random_seed: int = 20261203

    # Original facility-load envelope retained as a continuous scenario sweep.
    # Uniform sampling is a design-of-experiments choice, NOT a measured frequency.
    it_load_min_kw: float = 500.0
    it_load_max_kw: float = 2000.0

    # Workload is a scenario factor, not a sensor error or published population model.
    workload_min: float = 0.60
    workload_max: float = 1.00

    # Liquid-cooled data-centre return-water range reported in the review [16].
    source_temperature_min_c: float = 50.0
    source_temperature_max_c: float = 60.0

    # ASHRAE recommended IT inlet-air envelope reproduced in the DOE guide [20].
    # This is contextual metadata only; it is NOT used as ORC condenser temperature.
    it_inlet_air_min_c: float = 18.0
    it_inlet_air_max_c: float = 27.0

    # Condensing-temperature sweep from an ORC thermodynamic study [18].
    condenser_temperature_min_c: float = 30.0
    condenser_temperature_max_c: float = 45.0

    # A 5 K evaporator pinch is used in published low-temperature ORC analyses [19].
    evaporator_pinch_k: float = 5.0

    # Pump, motor, expander, and generator efficiencies use reference design values [18].
    expander_isentropic_efficiency: float = 0.70
    pump_isentropic_efficiency: float = 0.70
    pump_motor_efficiency: float = 0.90
    generator_efficiency: float = 0.95

    working_fluid: str = "R1233zd(E)"

    # 2025 U.S. average commercial electricity price, EIA [21].
    # This is a reference case only; replace with the data-centre's actual tariff.
    electricity_price_usd_per_kwh: float = 0.1337

    # No location was specified. Do not invent a grid factor.
    # Set this to a sourced regional factor (kg CO2e/kWh) before using emissions.
    grid_carbon_intensity_kg_per_kwh: float | None = None

    # Original maintenance-cost values had no traceable basis. Leave at zero unless
    # the user supplies a site-specific annual maintenance estimate.
    annual_maintenance_cost_usd: float = 0.0

    # Illustrative bounded temperature measurement error: ±1 °C from the cited
    # Coriolis meter specification [22]. Use only if the selected instrument matches.
    temperature_sensor_error_limit_c: float = 1.0

    output_dir: str = "orc_simulation_outputs"


CFG = ModelConfig()
N = CFG.n_samples
RNG = np.random.default_rng(CFG.random_seed)


# ---------------------------------------------------------------------------
# THERMODYNAMIC MODEL
# ---------------------------------------------------------------------------

def props(output: str, key1: str, value1: float, key2: str, value2: float) -> float:
    """CoolProp property wrapper; SI units: Pa, K, J/kg, J/(kg K). [17]"""
    return float(CP.PropsSI(output, key1, value1, key2, value2, CFG.working_fluid))


def calculate_orc(
    source_temperature_c: float,
    condenser_temperature_c: float,
    heat_available_kw: float,
) -> dict:
    """
    Simple subcritical ORC state calculation.

    State 1: saturated liquid at condenser pressure.
    State 2: actual pump outlet.
    State 3: saturated vapour at evaporator pressure.
    State 4: actual expander outlet.

    Pump and expander isentropic-efficiency definitions follow [18].
    """
    t_evap_c = source_temperature_c - CFG.evaporator_pinch_k
    t_cond_k = condenser_temperature_c + 273.15
    t_evap_k = t_evap_c + 273.15

    # A positive temperature lift is required for a power-producing cycle.
    if t_evap_k <= t_cond_k:
        return {"feasible": False, "reason": "Evaporator temperature is not above condenser temperature."}

    try:
        p_low = props("P", "T", t_cond_k, "Q", 0)
        p_high = props("P", "T", t_evap_k, "Q", 1)

        # Avoid supercritical operation in this simple subcritical model.
        p_critical = float(CP.PropsSI("pcrit", CFG.working_fluid))
        if p_high >= p_critical:
            return {"feasible": False, "reason": "Evaporator pressure reaches/exceeds critical pressure."}
        if p_high <= p_low:
            return {"feasible": False, "reason": "High-side pressure is not above low-side pressure."}

        # State 1: saturated liquid leaving condenser.
        h1 = props("H", "P", p_low, "Q", 0)
        s1 = props("S", "P", p_low, "Q", 0)

        # State 2s and actual pump outlet.
        h2s = props("H", "P", p_high, "S", s1)
        h2 = h1 + (h2s - h1) / CFG.pump_isentropic_efficiency

        # State 3: saturated vapour at evaporator pressure.
        h3 = props("H", "P", p_high, "Q", 1)
        s3 = props("S", "P", p_high, "Q", 1)

        # State 4s and actual expander outlet.
        h4s = props("H", "P", p_low, "S", s3)
        h4 = h3 - CFG.expander_isentropic_efficiency * (h3 - h4s)

        q_in_specific = h3 - h2
        turbine_work_specific = h3 - h4
        pump_work_specific = h2 - h1

        if q_in_specific <= 0 or turbine_work_specific <= 0:
            return {"feasible": False, "reason": "Non-positive specific heat input or expander work."}

        # Generator and pump-motor efficiencies convert shaft work to electrical
        # output/input. This follows the component-boundary convention in [18].
        net_electric_specific = (
            turbine_work_specific * CFG.generator_efficiency
            - pump_work_specific / CFG.pump_motor_efficiency
        )

        if net_electric_specific <= 0:
            return {"feasible": False, "reason": "Net electrical work is not positive."}

        # The heat source is modelled as an available thermal-power reservoir.
        # The working-fluid flow is sized so that the cycle uses that heat input.
        # A real plant needs source-loop flow, HX area, outlet-temperature and
        # full pinch-profile calculations; those are outside this screening model.
        q_in_kw = heat_available_kw
        wf_mass_flow_kg_s = q_in_kw * 1000.0 / q_in_specific
        gross_electric_kw = (
            wf_mass_flow_kg_s * turbine_work_specific
            * CFG.generator_efficiency / 1000.0
        )
        pump_electric_kw = (
            wf_mass_flow_kg_s * pump_work_specific
            / CFG.pump_motor_efficiency / 1000.0
        )
        net_electric_kw = gross_electric_kw - pump_electric_kw
        thermal_efficiency = net_electric_kw / q_in_kw

        return {
            "feasible": True,
            "reason": "",
            "evaporator_temperature_c": t_evap_c,
            "condenser_temperature_c": condenser_temperature_c,
            "low_pressure_kpa": p_low / 1000.0,
            "high_pressure_kpa": p_high / 1000.0,
            "working_fluid_mass_flow_kg_s": wf_mass_flow_kg_s,
            "heat_input_kw": q_in_kw,
            "gross_electricity_kw": gross_electric_kw,
            "pump_electricity_kw": pump_electric_kw,
            "net_electricity_kw": net_electric_kw,
            "orc_thermal_efficiency_pct": 100.0 * thermal_efficiency,
        }
    except ValueError as exc:
        return {"feasible": False, "reason": f"CoolProp state error: {exc}"}


# ---------------------------------------------------------------------------
# SCENARIO GENERATION AND UNCERTAINTY
# ---------------------------------------------------------------------------

def run_simulation() -> pd.DataFrame:
    # Continuous uniform sampling is used to cover the design envelope evenly.
    # It is not a claim that real facilities occur with a uniform probability.
    it_load_kw = RNG.uniform(CFG.it_load_min_kw, CFG.it_load_max_kw, N)
    workload = RNG.uniform(CFG.workload_min, CFG.workload_max, N)
    source_temp_true_c = RNG.uniform(
        CFG.source_temperature_min_c, CFG.source_temperature_max_c, N
    )
    condenser_temp_true_c = RNG.uniform(
        CFG.condenser_temperature_min_c, CFG.condenser_temperature_max_c, N
    )
    it_inlet_air_c = RNG.uniform(
        CFG.it_inlet_air_min_c, CFG.it_inlet_air_max_c, N
    )

    # The original code's rack-density variable was not used in any energy
    # equation and no source was supplied for its distribution. It is omitted.
    # Facility IT electrical power is assumed to leave as heat at steady state:
    # the model does not apply the old (1 - "efficiency") multiplier.
    electrical_it_load_kw = it_load_kw * workload
    heat_available_kw = electrical_it_load_kw

    # Bounded simulated measurement error, not physical process fluctuation.
    # Manufacturer accuracy is a maximum bound, not a Gaussian standard deviation.
    temp_err_source_c = RNG.uniform(
        -CFG.temperature_sensor_error_limit_c,
        CFG.temperature_sensor_error_limit_c, N
    )
    temp_err_cond_c = RNG.uniform(
        -CFG.temperature_sensor_error_limit_c,
        CFG.temperature_sensor_error_limit_c, N
    )
    source_temp_measured_c = source_temp_true_c + temp_err_source_c
    condenser_temp_measured_c = condenser_temp_true_c + temp_err_cond_c

    records = []
    for i in range(N):
        result = calculate_orc(
            source_temp_measured_c[i],
            condenser_temp_measured_c[i],
            heat_available_kw[i],
        )

        record = {
            "IT_Rated_Load_kW": it_load_kw[i],
            "Workload_Factor": workload[i],
            "IT_Electrical_Load_kW": electrical_it_load_kw[i],
            "Heat_Available_kWth": heat_available_kw[i],
            "Source_Temperature_True_C": source_temp_true_c[i],
            "Source_Temperature_Measured_C": source_temp_measured_c[i],
            "Source_Temperature_Error_C": temp_err_source_c[i],
            "Condenser_Temperature_True_C": condenser_temp_true_c[i],
            "Condenser_Temperature_Measured_C": condenser_temp_measured_c[i],
            "Condenser_Temperature_Error_C": temp_err_cond_c[i],
            "IT_Inlet_Air_Temperature_C": it_inlet_air_c[i],
            "Working_Fluid": CFG.working_fluid,
            "Feasible": result["feasible"],
            "Infeasibility_Reason": result["reason"],
        }
        for key in (
            "evaporator_temperature_c", "condenser_temperature_c",
            "low_pressure_kpa", "high_pressure_kpa",
            "working_fluid_mass_flow_kg_s", "heat_input_kw",
            "gross_electricity_kw", "pump_electricity_kw",
            "net_electricity_kw", "orc_thermal_efficiency_pct",
        ):
            record[key] = result.get(key, np.nan)
        records.append(record)

    df = pd.DataFrame(records)

    # Financial outputs are rates for a one-hour operating interval.
    # EIA commercial tariff is a US reference value; replace for another location.
    price = CFG.electricity_price_usd_per_kwh
    df["Electricity_Price_USD_per_kWh"] = price
    df["Baseline_Electricity_Cost_USD_per_hour"] = (
        df["IT_Electrical_Load_kW"] * price
    )
    df["Net_Grid_Demand_kW"] = (
        df["IT_Electrical_Load_kW"] - df["net_electricity_kw"].fillna(0.0)
    )
    df["Net_Grid_Electricity_Cost_USD_per_hour"] = (
        df["Net_Grid_Demand_kW"] * price
    )
    df["Electricity_Cost_Saving_USD_per_hour"] = (
        df["net_electricity_kw"].fillna(0.0) * price
    )

    if CFG.grid_carbon_intensity_kg_per_kwh is None:
        df["Grid_Carbon_Intensity_kgCO2e_per_kWh"] = np.nan
        df["Baseline_Grid_Emissions_kgCO2e_per_hour"] = np.nan
        df["Post_ORC_Grid_Emissions_kgCO2e_per_hour"] = np.nan
        df["Avoided_Grid_Emissions_kgCO2e_per_hour"] = np.nan
    else:
        factor = CFG.grid_carbon_intensity_kg_per_kwh
        df["Grid_Carbon_Intensity_kgCO2e_per_kWh"] = factor
        df["Baseline_Grid_Emissions_kgCO2e_per_hour"] = (
            df["IT_Electrical_Load_kW"] * factor
        )
        df["Post_ORC_Grid_Emissions_kgCO2e_per_hour"] = (
            df["Net_Grid_Demand_kW"] * factor
        )
        df["Avoided_Grid_Emissions_kgCO2e_per_hour"] = (
            df["net_electricity_kw"].fillna(0.0) * factor
        )

    # Annualised values assume the sampled operating point persists for 8,760 h.
    # This is a full-load-equivalent extrapolation, not an annual operating forecast.
    df["Annual_Electricity_Cost_Saving_USD"] = (
        df["Electricity_Cost_Saving_USD_per_hour"] * 8760.0
        - CFG.annual_maintenance_cost_usd
    )
    if CFG.grid_carbon_intensity_kg_per_kwh is not None:
        df["Annual_Avoided_Grid_Emissions_tCO2e"] = (
            df["Avoided_Grid_Emissions_kgCO2e_per_hour"] * 8760.0 / 1000.0
        )
    else:
        df["Annual_Avoided_Grid_Emissions_tCO2e"] = np.nan

    return df


# ---------------------------------------------------------------------------
# OUTPUTS
# ---------------------------------------------------------------------------

def create_graphs(df: pd.DataFrame, output_dir: Path) -> None:
    feasible = df[df["Feasible"]].copy()
    if feasible.empty:
        warnings.warn("No feasible ORC samples; graphs requiring ORC output are skipped.")
        return

    # Graph 1: source load vs ORC electricity, coloured by IT inlet-air temperature.
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        feasible["IT_Electrical_Load_kW"],
        feasible["net_electricity_kw"],
        c=feasible["IT_Inlet_Air_Temperature_C"],
        cmap="coolwarm", alpha=0.7
    )
    plt.colorbar(scatter, label="IT inlet-air temperature (°C)")
    plt.xlabel("IT electrical load (kW)")
    plt.ylabel("Net ORC electricity (kW)")
    plt.title("Net ORC Electricity vs Data-Centre IT Load")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "graph1_load_vs_orc_electricity.png", dpi=180)
    plt.close()

    # Graph 2: baseline electricity cost vs hourly saving.
    plt.figure(figsize=(10, 6))
    plt.scatter(
        feasible["Baseline_Electricity_Cost_USD_per_hour"],
        feasible["Electricity_Cost_Saving_USD_per_hour"],
        alpha=0.7, color="orange"
    )
    plt.xlabel("Baseline electricity cost (USD/hour)")
    plt.ylabel("Electricity cost saving (USD/hour)")
    plt.title("Electricity Cost Saving vs Baseline Cost")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "graph2_cost_vs_saving.png", dpi=180)
    plt.close()

    # Graph 3: grid emissions vs grid demand (only if a grid factor was supplied).
    if CFG.grid_carbon_intensity_kg_per_kwh is not None:
        plt.figure(figsize=(10, 6))
        plt.scatter(
            feasible["Net_Grid_Demand_kW"],
            feasible["Post_ORC_Grid_Emissions_kgCO2e_per_hour"],
            alpha=0.7, color="green"
        )
        plt.xlabel("Net grid demand (kW)")
        plt.ylabel("Grid emissions (kg CO2e/hour)")
        plt.title("Grid Emissions vs Net Grid Demand")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "graph3_emissions_vs_grid_demand.png", dpi=180)
        plt.close()
    else:
        print(
            "Graph 3 skipped: set grid_carbon_intensity_kg_per_kwh to a "
            "location-specific, sourced value in ModelConfig."
        )

    # Additional diagnostic: cycle thermal efficiency against source temperature.
    plt.figure(figsize=(10, 6))
    plt.scatter(
        feasible["Source_Temperature_Measured_C"],
        feasible["orc_thermal_efficiency_pct"],
        alpha=0.65
    )
    plt.xlabel("Measured heat-source temperature (°C)")
    plt.ylabel("ORC net thermal efficiency (%)")
    plt.title("ORC Thermal Efficiency vs Heat-Source Temperature")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "graph4_efficiency_vs_source_temperature.png", dpi=180)
    plt.close()


def main() -> None:
    output_dir = Path(CFG.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = run_simulation()
    csv_path = output_dir / "datacenter_orc_simulated_values.csv"
    df.to_csv(csv_path, index=False)
    create_graphs(df, output_dir)

    feasible_count = int(df["Feasible"].sum())
    print(f"CSV created: {csv_path.resolve()}")
    print(f"Samples: {len(df)}")
    print(f"Thermodynamically feasible samples: {feasible_count}")
    print(f"Feasibility fraction: {feasible_count / len(df):.1%}")
    if feasible_count:
        print(
            "Mean net ORC electricity (feasible samples): "
            f"{df.loc[df['Feasible'], 'net_electricity_kw'].mean():.3f} kW"
        )
        print(
            "Mean ORC thermal efficiency (feasible samples): "
            f"{df.loc[df['Feasible'], 'orc_thermal_efficiency_pct'].mean():.3f}%"
        )
    print(f"Graphs and CSV saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
