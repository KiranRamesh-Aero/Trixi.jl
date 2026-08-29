export Matsushita2ParamIBL, initial_condition_rayleigh, 
   flux_central_ibl, flux_roe_ibl, flux_lax_friedrichs_ibl, 
   flux_hll_ibl, source_terms_matsushita2paramibl, IndicatorDeltaGradient, correlate
using Polynomials

@muladd begin
   #! format: noindent
   
   @doc raw"""
   Matsushita2ParamIBL
   
2 parameter IBL by Matsushita & Akamatsu 
"""
   
   struct Matsushita2ParamIBL{RealT <: Real} <:
      AbstractIntegralBoundaryLayerEquations{1, 2}
      U::Function
      Ux::Function 
      Ut::Function    
      U_max::RealT    
      
      function Matsushita2ParamIBL(U::Function, Ux::Function, Ut::Function, U_max::RealT) where {RealT <: Real}
         return new{typeof(U_max)}(U, Ux, Ut, U_max)
      end
   end
   
   function varnames(::typeof(cons2cons), ::Matsushita2ParamIBL)
      ("delta", "delta*(E+1)")
   end
   varnames(::typeof(cons2prim), ::Matsushita2ParamIBL) = ("delta", "E")
   
"""
    initial_condition_rayleigh(x, t, equations::CompressibleEulerEquations1D)
   
The surface is initially assumed to be covered in a boundary layer of Rayleigh type 
"""
   function initial_condition_rayleigh(x, t, equations::Matsushita2ParamIBL)
      E = 0.4142
      B = 131.9*E^3 - 167.32*E^2 + 76.642*E - 11.068
      del = sqrt(B * 0.005)
      return SVector(del, del*(E+1))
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
   
   @inline function source_terms_matsushita2paramibl(u, x, t, equations::Matsushita2ParamIBL)
      x1, = x
      
      U_at_x = equations.U(x1)
      Ux_at_x = equations.Ux(x1)
      Ut_at_x = equations.Ut(x1)
      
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
   
   # Convert conservative variables to primitive
   @inline function cons2prim(u, equations::Matsushita2ParamIBL)
      del = u[1]
      E = u[2]/u[1] - 1.
      
      return SVector(del, E)
   end
   
   @inline function prim2cons(prim, equations::Matsushita2ParamIBL)
      del, E = prim
      
      return SVector(del, del*(E + 1.))
   end
   
   @inline function ws(u, U_max)
      del = u[1]
      E = u[2]/u[1] - 1.
      F, _, _, dfde = correlate(u)
      lambda_0 = U_max^2*(E*dfde - F)
      lambda_1 = -U_max*(dfde - 1.)
      lambda_2 = 1.
      
      ws_P, ws_N = real(roots(Polynomials.Polynomial([lambda_0, lambda_1, lambda_2])))
      
      ws = max(ws_P, ws_N)
      return ws_P, ws_N, ws
   end
   
   @inline function max_abs_speeds(u, x, equations::Matsushita2ParamIBL)
      U_max = equations.U(x[1])
      ws_P, ws_N, ws = ws(u, equations.U_max)
      return (ws,)
   end
   
   @inline function max_abs_speed_naive(u_ll, u_rr, x, orientation::Integer, equations::Matsushita2ParamIBL)
      # Use maximum value of U in your domain for conservative estimate
      U_max = equations.U(x[1])
      
      ws_ll_P, ws_ll_N, ws_ll = ws(u_ll, U_max)
      ws_rr_P, ws_rr_N, ws_rr = ws(u_rr, U_max)
      
      # Return the maximum wave speed
      return max(ws_ll, ws_rr)
   end
   
   @inline function max_abs_speed(u_ll, u_rr, x, orientation::Integer, equations::Matsushita2ParamIBL)
      # Use local U value instead of U_max
      U_at_x = equations.U(x[1])
      ws_ll_P, ws_ll_N, ws_ll = ws(u_ll, U_at_x)
      ws_rr_P, ws_rr_N, ws_rr = ws(u_rr, U_at_x)
      return max(ws_ll, ws_rr)
   end
   
   # Calculate 1D flux for a single point
   @inline function flux(u, x, orientation::Integer, equations::Matsushita2ParamIBL)
      del = u[1]
      E = u[2]/u[1] - 1.
      F, _, _, _ = correlate(u)
      U_at_x = equations.U(x[1])
      
      # Ignore orientation since it is always "1" in 1D
      f1 = U_at_x*E*del
      f2 = U_at_x*F*del
      
      return SVector(f1, f2)
   end
   
   @inline function flux(u, orientation::Integer, equations::Matsushita2ParamIBL)
      error("Flux calculation requires spatial coordinate x for IBL equations")
   end
   
   # Base flux struct for IBL equations
   abstract type AbstractIBLNumericalFlux end
   
   # Roe-type flux
   struct FluxRoeIBL <: AbstractIBLNumericalFlux end
   const flux_roe_ibl = FluxRoeIBL()
   
   # Lax-Friedrichs type flux
   struct FluxLaxFriedrichsIBL <: AbstractIBLNumericalFlux end
   const flux_lax_friedrichs_ibl = FluxLaxFriedrichsIBL()
   
   # HLL type flux
   struct FluxHLLIBL <: AbstractIBLNumericalFlux end
   const flux_hll_ibl = FluxHLLIBL()
   
   # Central flux
   struct FluxCentralIBL <: AbstractIBLNumericalFlux end
   const flux_central_ibl = FluxCentralIBL()
   
   # Implement each flux type
   # Modify numerical fluxes to respect the splitting
   @inline function (numflux::FluxRoeIBL)(u_ll, u_rr, x, orientation::Integer, 
      equations::Matsushita2ParamIBL)
      # Extract E values
      E_ll = u_ll[2]/u_ll[1] - 1.
      E_rr = u_rr[2]/u_rr[1] - 1.
      
      if E_ll > 0.0699 && E_rr > 0.0699
         # Use left state for forward difference
         return flux(u_ll, x, orientation, equations)
      elseif E_ll <= 0.0699 && E_rr <= 0.0699
         # Use right state for backward difference
         return flux(u_rr, x, orientation, equations)
      else
         # For mixed case, use standard Roe average
         f_ll = flux(u_ll, x, orientation, equations)
         f_rr = flux(u_rr, x, orientation, equations)
         lambda_max = max_abs_speed(u_ll, u_rr, x, orientation, equations)
         return 0.5 * (f_ll + f_rr - lambda_max * (u_rr - u_ll))
      end
   end
   
   @inline function (numflux::FluxLaxFriedrichsIBL)(u_ll, u_rr, x, orientation::Integer, 
      equations::Matsushita2ParamIBL)
      # Lax-Friedrichs flux implementation
      f_ll = flux(u_ll, x, orientation, equations)
      f_rr = flux(u_rr, x, orientation, equations)
      lambda = max_abs_speed(u_ll, u_rr, x, orientation, equations)
      return 0.5 * (f_ll + f_rr - lambda * (u_rr - u_ll))
   end
   
   @inline function (numflux::FluxHLLIBL)(u_ll, u_rr, x, orientation::Integer, 
      equations::Matsushita2ParamIBL)
      # HLL flux implementation
      f_ll = flux(u_ll, x, orientation, equations)
      f_rr = flux(u_rr, x, orientation, equations)
      
      # Get wave speeds
      U_at_x = equations.U(x[1])
      ws_ll_P, ws_ll_N, _ = ws(u_ll, U_at_x)
      ws_rr_P, ws_rr_N, _ = ws(u_rr, U_at_x)
      
      s_l = min(ws_ll_N, ws_rr_N)
      s_r = max(ws_ll_P, ws_rr_P)
      
      # HLL average
      if s_l >= 0
         return f_ll
      elseif s_r <= 0
         return f_rr
      else
         return (s_r * f_ll - s_l * f_rr + s_l * s_r * (u_rr - u_ll)) / (s_r - s_l)
      end
   end
   
   @inline function (numflux::FluxCentralIBL)(u_ll, u_rr, x, orientation::Integer, 
      equations::Matsushita2ParamIBL)
      # Simple central flux
      f_ll = flux(u_ll, x, orientation, equations)
      f_rr = flux(u_rr, x, orientation, equations)
      return 0.5 * (f_ll + f_rr)
   end
   
   function Trixi.default_analysis_integrals(equations::Matsushita2ParamIBL)
      # Return an empty tuple since we don't have entropy or other special integrals to compute
      return ()
   end
   

   struct IndicatorDeltaGradient
      threshold::Float64
      alpha_max::Float64
      alpha_min::Float64
  end
  
  function (indicator::IndicatorDeltaGradient)(u, mesh, equations, dg, cache)
      # Get necessary sizes
      n_elements = nelements(dg, cache)
      alpha = zeros(eltype(u), n_elements)
      
      # Loop over elements
      for element in 1:n_elements
          # Get solution values in this element
          u_local = get_node_vars(u, equations, dg, cache, element)
          delta = first.(u_local)  # Extract delta values (u[1])
          
          # Compute approximate derivative using difference between end nodes
          delta_derivative = abs(delta[end] - delta[1]) / (dg.basis.nodes[end] - dg.basis.nodes[1])
          
          # Set alpha based on derivative magnitude
          if delta_derivative > indicator.threshold
              alpha[element] = indicator.alpha_max
          else
              alpha[element] = indicator.alpha_min
          end
      end
      
      return alpha
  end
  
  # Usage example:
  # indicator_sc = IndicatorDeltaGradient(1.0, # threshold
  #                                      1.0, # alpha_max
  #                                      0.0) # alpha_min
   
end

