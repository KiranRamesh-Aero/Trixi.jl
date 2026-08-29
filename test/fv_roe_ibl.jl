using LinearAlgebra
using Polynomials

struct FVMesh
    x_faces::Vector{Float64}    # face coordinates
    x_centers::Vector{Float64}  # cell center coordinates
    dx::Float64                 # uniform cell size
    ncells::Int                # number of cells
end

struct Parameters
    # Add your equation parameters here
    U::Function                # U(x) function
    Ux::Function
    Ut::Function
end

function create_mesh(x_min, x_max, ncells)
    dx = (x_max - x_min) / ncells
    x_faces = collect(range(x_min, x_max, length=ncells+1))
    x_centers = [(x_faces[i] + x_faces[i+1])/2 for i in 1:ncells]
    
    FVMesh(x_faces, x_centers, dx, ncells)
end
 
 function correlate(u)
    del = u[1]
    E = u[2]/u[1] - 1.
    
    # Polynomial for F
    F = 4.8274*E^4 - 5.9816*E^3 + 4.0274*E^2 + 0.23247*E + 0.15174
    
    # Piecewise definition for B
    if E < -0.0616
        B = -225.86*E^3 - 3016.6*E^2 - 208.68*E - 17.915
    else
        B = 131.9*E^3 - 167.32*E^2 + 76.642*E - 11.068
    end
    
    # Piecewise definition for S
    if E < -0.0582
        S = 451.55*E^3 + 2010*E^2 + 138.96*E + 11.296
    else
        S = -96.739*E^3 + 117.74*E^2 - 46.432*E + 6.8074
    end
    
    # Derivative of F with respect to E
    dfde = 4*4.8274*E^3 - 3*5.9816*E^2 + 2*4.0274*E + 0.23247
    
    return F, B, S, dfde
 end

@inline function ws(u, U_max)
    del = u[1]
    E = u[2]/u[1] - 1.
    F, _, _, dfde = correlate(u)
    lambda_0 = U_max^2*(E*dfde - F)
    lambda_1 = -U_max*(dfde - 1.)
    lambda_2 = 1.
 
    ws_P, ws_N = real(roots(Polynomials.Polynomial([lambda_0, lambda_1, lambda_2])))
                    
    return ws_P, ws_N
 end



# Your physical flux function
function physical_flux(u, x, params)
   del = u[1]
   E = u[2]/u[1] - 1.
   F, _, _, _ = correlate(u)
   U_at_x = params.U(x)

   # Ignore orientation since it is always "1" in 1D
   f1 = U_at_x*E*del
   f2 = U_at_x*F*del
   return [f1, f2]
end

# Source terms
function compute_source!(du, u, x, t, params)
    del = u[1]
    E = u[2]/u[1] - 1

    U_at_x = params.U(x[1])
    Ux_at_x = params.Ux(x[1])
    Ut_at_x = params.Ut(x[1])

    F, B, S, _ = correlate(u)
     
     # Avoid division by zero
     if abs(del) < 1e-10
         del = 1e-10
     end
 
     if abs(U_at_x) < 1e-10
         # At stagnation point/separation, set to a small value
         U_at_x = 1e-10
     end
    
    s1 = B / (2 * del) - del * Ut_at_x / U_at_x - (E + 1) * del * Ux_at_x 
    s2 = S / del - 2 * E * del * Ut_at_x / U_at_x - 2 * F * del * Ux_at_x 
    du[1] += s1
    du[2] += s2
end

# Compute eigenvalues and eigenvectors for Roe averaging
function roe_averages(ul, ur, x_interface, params)
    # Extract left and right states
    uavg = 0.5 * (ul + ur)

    # Get U at interface
    U_x = params.U(x_interface)

    # Get eigenvalues and eigenvectors
    λ₁, λ₂ = ws(uavg, U_x)
    
    # Construct right eigenvectors
    R = zeros(2, 2)
    R[:,1] = [1, λ₁]  # Right eigenvector for λ₁
    R[:,2] = [1, λ₂]  # Right eigenvector for λ₂
    
    # Compute left eigenvectors (L = R⁻¹)
    det = R[1,1]*R[2,2] - R[1,2]*R[2,1]
    L = [R[2,2]/det  -R[1,2]/det;
         -R[2,1]/det  R[1,1]/det]
    
    return [λ₁, λ₂], R, L
end

# Numerical flux function using Roe solver
function numerical_flux(ul, ur, x_interface, params)
    # Get Roe-averaged eigenstructure
    λs, R, L = roe_averages(ul, ur, x_interface, params)
    
    # Compute left and right fluxes
    fl = physical_flux(ul, x_interface, params)
    fr = physical_flux(ur, x_interface, params)
    
    # Roe flux formula: 1/2(FL + FR - R|Λ|L(UR - UL))
    flux = 0.5 * (fl + fr - R * Diagonal(abs.(λs)) * L * (ur - ul))
    
    return flux
end

#Modified update function to include source terms
function update_solution!(u_new, u, mesh, dt, t, params)
    for i in 2:(mesh.ncells-1)
        # Compute fluxes at cell interfaces
        flux_left = numerical_flux(u[:,i-1], u[:,i], mesh.x_faces[i], params)
        flux_right = numerical_flux(u[:,i], u[:,i+1], mesh.x_faces[i+1], params)
        
        # Initialize with flux contributions
        u_new[:,i] = u[:,i] - (dt/mesh.dx) * (flux_right - flux_left)
        
        # Add source term contribution
        compute_source!(u_new[:,i], u[:,i], mesh.x_centers[i], t, params)
    end
    
    # Apply boundary conditions
    apply_boundary_conditions!(u_new, u, mesh, params)
end


function apply_boundary_conditions!(u_new, u, mesh, params)
    # Dirichlet at start
    #u_new[:,1] = initial_condition(mesh.x_centers[1], 0.0)  # Replace with your Dirichlet values
    u_new[:,1] = u_new[:,2]

    # Extrapolation at end
    u_new[:,end] = u_new[:,end-1]
end

# function apply_boundary_conditions!(u_new, u, mesh, params)
#     # For x=0 boundary, use characteristic-based approach
#     # Get eigenvalues at boundary to determine flow direction
#     λs, _, _ = roe_averages(u[:,1], u[:,2], mesh.x_faces[1], params)
    
#     if all(λs .> 0)
#         # Supersonic inflow - specify all variables
#         u_new[:,1] = initial_condition(mesh.x_centers[1], 0.0)
#     elseif all(λs .< 0)
#         # Supersonic outflow - extrapolate all variables
#         u_new[:,1] = u_new[:,2]
#     else
#         # Subsonic flow - use combination of specified and extrapolated values
#         # You might need to adjust this based on your specific physics
#         del_boundary = initial_condition(mesh.x_centers[1], 0.0)[1]
#         E_boundary = u_new[:,2][2]/u_new[:,2][1] - 1  # Extrapolate E
#         u_new[:,1] = [del_boundary, del_boundary*(E_boundary + 1)]
#     end
    
#     # Extrapolation at end (assuming outflow)
#     u_new[:,end] = u_new[:,end-1]
# end

# Main solver function
function solve(mesh, params; t_final=1.0, cfl=0.5)
    # Initialize solution array (2 x ncells for your system)
    u = zeros(2, mesh.ncells)
    u_new = similar(u)
    
    # Set initial conditions
    for i in 1:mesh.ncells
        u[:,i] = initial_condition(mesh.x_centers[i], 0.0)
    end
    
    # Time stepping
    t = 0.0
    while t < t_final
        println(t)
        # Compute maximum wave speed for CFL condition
        max_speed = maximum([maximum(abs.(roe_averages(u[:,i], u[:,i+1], 
                           mesh.x_faces[i+1], params)[1])) 
                           for i in 1:(mesh.ncells-1)])
        
        dt = cfl * mesh.dx / max_speed
        dt = min(dt, t_final - t)
        
        # Update solution
        update_solution!(u_new, u, mesh, dt, t, params)
        
        # Update time and solution
        t += dt
        u, u_new = u_new, u
    end
    
    return u
end

function initial_condition(x, t)
    E = 0.4142
    B = 131.9*E^3 - 167.32*E^2 + 76.642*E - 11.068
    del = sqrt(B * 0.005)
    return [del, del*(E+1)]
 end
 

x_min, x_max = 0.0, 3.1414
ncells = 400
mesh = create_mesh(x_min, x_max, ncells)

U(x) = 2*sin(x)
Ux(x) = 2*cos(x)
Ut(x) = x*0.
params = Parameters(U, Ux, Ut)

solution = solve(mesh, params, t_final=0.35, cfl=0.5)
