using OrdinaryDiffEqSSPRK, OrdinaryDiffEqLowStorageRK
using Trixi

# Define the freestream velocity functions
function U(x)
    return 2 * sin(x)
end

function Ux(x)
    return 2 * cos(x)
end

function Ut(t)
    return t*0.0  # Steady flow for now
end

# Boundary conditions

# Create equations with the defined freestream velocity functions
equations = Trixi.Matsushita2ParamIBL(U, Ux, Ut, 0.0)

basis = LobattoLegendreBasis(3)

indicator_sc = IndicatorDeltaGradient(5.0,  # adjust threshold as needed
                                     1.0,   # maximum blending (pure FV)
                                     0.0)   # minimum blending (pure DG)

volume_flux = flux_roe_ibl
surface_flux = flux_lax_friedrichs_ibl

volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                               volume_flux_dg = volume_flux,
                                               volume_flux_fv = surface_flux)

# Create solver (can choose different fluxes)
solver = DGSEM(basis, surface_flux, volume_integral)


# Alternative fluxes:
# solver = DGSEM(polydeg=3, surface_flux=flux_lax_friedrichs_ibl)
# solver = DGSEM(polydeg=3, surface_flux=flux_hll_ibl)
# solver = DGSEM(polydeg=3, surface_flux=flux_central_ibl)

# Create mesh
coordinates_min = (0.0,)
coordinates_max = (3.1414,)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level=7,
                n_cells_max=10_000, periodicity=false)

# Create boundary conditions dictionary
boundary_conditions = (x_neg=BoundaryConditionDirichlet(initial_condition_rayleigh),
                      x_pos=boundary_condition_do_nothing)

initial_condition = initial_condition_rayleigh

                      
# Create semi-discretization
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver,
                                   source_terms = source_terms_matsushita2paramibl,  
                                   boundary_conditions=boundary_conditions)

# Create ODE problem
tspan = (0.0, 1.5)
ode = semidiscretize(semi, tspan)

# Create callbacks for analysis and output
summary_callback = SummaryCallback()
analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval=analysis_interval)
alive_callback = AliveCallback(analysis_interval=analysis_interval)
save_solution = SaveSolutionCallback(interval=100,
                                   save_initial_solution=true,
                                   save_final_solution=true)

callbacks = CallbackSet(summary_callback,
                       analysis_callback,
                       alive_callback,
                       save_solution)

# Solve ODE problem
sol = solve(ode, SSPRK43(),
           dt=1.0e-3, # CFL condition will be determined automatically
           save_everystep=false, callback=callbacks);

# Return the final solution
return sol

function get_delta_E(sol)
    # Get final solution state
    u_final = sol.u[end]
    
    # Separate interleaved values
    delta_values = u_final[1:2:end]  # odd indices
    E_values = u_final[2:2:end]./u_final[1:2:end] .- 1.      # even indices
    
    # Get x coordinates (assuming uniform grid)
    x = LinRange(0.0, 3.1414, length(delta_values))
    
    return x, delta_values, E_values
end

x, delta, E = get_delta_E(sol)
plot(x, delta, label="δ", xlabel="x", title="IBL Solution")
#plot!(x, E, label="E")