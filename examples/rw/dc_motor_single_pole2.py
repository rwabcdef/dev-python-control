# Calculation of PI controller gains (Kp & Ki)
# for a single real pole plant, using pole-zero cancellation method (method 1),
# then conversion of the continuous PI to a discrete (z domain) controller and
# its difference equation.
#
# plant:
# G(s) = A / (s + p)
# G(s) = 25 / (s + 0.5)
#
# single pole at -0.5, time constant = 2
# steady state gain = 25/0.5 = 50
#-------------------------------
#
# Inputs to gain calculation
# A = 97     # from G(s)
# p = 1.57    # from G(s)
# tc = 0.5   # required new time constant
# Ts = 0.02  # sample period of the digital controller
#
# See docs/pi_tuning_single_pole.docx and docs/discretisation_single_pole.docx
import math

# Input params - from G(s)
A = 97.0     # from G(s)
p = 1.57     # from G(s)

# chosen (desired) time constant
tc = 0.5     # required new time constant (will settle in 4S)

# sample period for the discrete controller (rule of thumb: Ts <= tc/10)
Ts = 0.02

#------------------------------- continuous PI (method 1)
Kp = 1.0 / (A * tc)

Ki = p / (A * tc)

print("Continuous PI (pole-zero cancellation)")
print(f"  Kp: {Kp}     Ki: {Ki}")
print(f"  C(s) = {Kp:.6g} (s + {Ki / Kp:.6g}) / s      closed-loop pole s = {-1.0 / tc:.6g}")
if Ts > tc / 10:
    print(f"  WARNING: Ts = {Ts} > tc/10 = {tc / 10:.4g}; the discrete loop will differ from the design")
print()


#------------------------------- discrete PI from continuous Kp & Ki
# Every method gives   C(z) = U(z)/E(z) = (b0 z + b1) / (z - 1)
# and the difference equation   u[k] = u[k-1] + b0 e[k] + b1 e[k-1]
def sgn(c):
    """Format a coefficient with a spaced sign, e.g. '- 0.0995'."""
    return f"{'+' if c >= 0 else '-'} {abs(c):.6g}"


def pi_coeffs(Kp, Ki, Ts, method):
    """Return (b0, b1) for C(z) = (b0 z + b1)/(z - 1)."""
    if method == "tustin":        # s = (2/Ts)(z - 1)/(z + 1), trapezoidal integration
        return Kp + Ki * Ts / 2, -(Kp - Ki * Ts / 2)
    if method == "backward":      # s = (z - 1)/(Ts z)
        return Kp + Ki * Ts, -Kp
    if method == "forward":       # s = (z - 1)/Ts  (same as ZOH applied to C(s))
        return Kp, -(Kp - Ki * Ts)
    raise ValueError(method)


#------------------------------- plant, ZOH equivalent: G(z) = (1 - z^-1) Z{G(s)/s} = b/(z - alpha)
alpha = math.exp(-p * Ts)
b = (A / p) * (1 - alpha)

print(f"Discrete, Ts = {Ts} s")
print(f"  Plant (ZOH):  G(z) = {b:.6g} / (z - {alpha:.6g})      DC gain {b / (1 - alpha):.6g}")
print(f"                y[k] = {alpha:.6g} y[k-1] + {b:.6g} u[k-1]")
print()

for method in ("tustin", "backward", "forward"):
    b0, b1 = pi_coeffs(Kp, Ki, Ts, method)
    # closed-loop poles: roots of (z - 1)(z - alpha) + b(b0 z + b1) = 0
    #   z^2 + (b b0 - 1 - alpha) z + (alpha + b b1) = 0
    c1, c0 = b * b0 - 1 - alpha, alpha + b * b1
    disc = c1 * c1 - 4 * c0
    if disc >= 0:
        poles = [(-c1 + s * math.sqrt(disc)) / 2 for s in (1, -1)]
        pole_txt = ", ".join(f"{z:.6g}" for z in poles)
    else:
        pole_txt = f"{-c1 / 2:.6g} +/- {math.sqrt(-disc) / 2:.6g}j"
    print(f"  Controller ({method}):")
    print(f"    C(z) = ({b0:.6g} z {sgn(b1)}) / (z - 1)      zero at z = {-b1 / b0:.6g}")
    print(f"    u[k] = u[k-1] {sgn(b0)} e[k] {sgn(b1)} e[k-1]")
    print(f"    closed-loop poles z = {pole_txt}")
    print()

# Parallel (position) form of the Tustin PI, convenient for output limits / anti-windup:
#   I[k] = I[k-1] + (Ki*Ts/2)(e[k] + e[k-1]);   u[k] = Kp e[k] + I[k]
print("Tustin, parallel form (for anti-windup):")
print(f"  I[k] = I[k-1] + {Ki * Ts / 2:.6g} (e[k] + e[k-1])")
print(f"  u[k] = {Kp:.6g} e[k] + I[k]")
print()
print(f"Expected closed-loop pole (continuous -1/tc mapped): z = exp(-Ts/tc) = {math.exp(-Ts / tc):.6g}")
print(f"Cancelled plant pole: z = exp(-p Ts) = {alpha:.6g}")
