using OrdinaryDiffEqSSPRK, OrdinaryDiffEqLowStorageRK
using Trixi
using ForwardDiff

# Define the freestream velocity functions
function U(x,t)
    xsep = 0.6*pi
    #ush = 1.9
    angle = 0.5
    gamma = 0.01 #0.5*ush*ush*0.003
    dist = 0.01 #ush*dt
    xloc = xsep + dist

    if t < 1.4
        u = 2 * sin(x)
        #if u < 1e-10
        #    u = 1e-10
        # end
        return u
    else
        u = 2 * sin(x) - gamma*dist/(2*pi)/(dist^2 + (x-xloc)^2)
        #if u < 1e-10
        #    u = 1e-10
        #end
        return u
    end
end

function Ux(x,t)
    return ForwardDiff.derivative(x->U(x,t),x)
end

function Ut(x,t)
    return ForwardDiff.derivative(t->U(x,t),x)  # Steady flow for now
end

@inline function source_terms_matsushita2paramibl_time(u, x, t, equations::Matsushita2ParamIBL)
    x1, = x
    
    U_at_x = equations.U(x1,t)
    Ux_at_x = equations.Ux(x1,t)
    Ut_at_x = equations.Ut(x1,t)
    
    del = u[1]
    E = u[2]/u[1] - 1.
    F, B, S, _ = correlate(u)
    
    # Avoid division by zero
    if abs(del) < 1e-10
       del = 1e-10
    end
    
    if abs(U_at_x) < 1e-10
       # At stagnation point/separation, set to a small value
       U_at_x = 1e-10
    end
    
    # Source terms as provided
    s1 = B / (2 * del) - del * Ut_at_x / U_at_x - (E + 1) * del * Ux_at_x 
    s2 = S / del - 2 * E * del * Ut_at_x / U_at_x - 2 * F * del * Ux_at_x 
    
    return SVector(s1, s2)
 end

# Boundary conditions

# Create equations with the defined freestream velocity functions
equations = Trixi.Matsushita2ParamIBL(U, Ux, Ut, 0.0)

# Create solver (can choose different fluxes)
solver = DGSEM(polydeg=3, surface_flux=flux_lax_friedrichs_ibl)



# Alternative fluxes:
# solver = DGSEM(polydeg=3, surface_flux=flux_lax_friedrichs_ibl)
# solver = DGSEM(polydeg=3, surface_flux=flux_hll_ibl)
# solver = DGSEM(polydeg=3, surface_flux=flux_central_ibl)

# Create mesh
coordinates_min = (0.0,)
coordinates_max = (Float64(pi),)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level=7,
                n_cells_max=10_000, periodicity=false)

# Create boundary conditions dictionary
boundary_conditions = (x_neg=BoundaryConditionDirichlet(initial_condition_rayleigh),
                      x_pos=boundary_condition_do_nothing)

initial_condition = initial_condition_rayleigh

                      
# Create semi-discretization
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver,
                                   source_terms = source_terms_matsushita2paramibl_time,  
                                   boundary_conditions=boundary_conditions)

# Create ODE problem
tspan = (0.0, 2.5)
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