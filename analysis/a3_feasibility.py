#!/usr/bin/env python3
"""Stage 3: engineering feasibility, exact margin boundaries and tap-derived r.

All arithmetic uses the receiver card limits and the half-code (0.5 DN) ADC
tolerance. The two guarantees (both guides >=16 DN; swap label magnitude
>=14 DN for every allowed arm amplitude) are evaluated over the continuous
allowed fraction interval r in [0.15, 0.85].
"""
import json
from fractions import Fraction as F

card = json.load(open("/workspace/data/regional-origins-inputs/receiver-card.json"))
AL, AH = card["single_arm_label_amplitude_limits_DN"]          # 26, 30
GL, GH = card["single_arm_guide_amplitude_limits_DN"]          # 39, 41
RLO, RHI = card["allowed_receiver_fraction_left"]              # 0.15, 0.85
GUIDE_REQ = card["minimum_guaranteed_both_guides_DN"]          # 16
LABEL_REQ = card["minimum_migration_label_magnitude_DN"]        # 14
TOL = card["ADC_linear_DN_tolerance"]                          # 0.5

fAL, fAH, fGL, fGH = F(AL), F(AH), F(GL), F(GH)
fRLO, fRHI, fGQ, fLQ, fTOL = F(str(RLO)), F(str(RHI)), F(GUIDE_REQ), F(LABEL_REQ), F(str(TOL))

print("=== Guide guarantee: min(r*Gleft, (1-r)*Gright) >= 16 for all G in [39,41] ===")
r_guide_left = fGQ / fGL       # r >= 16/39
r_guide_right = 1 - fGQ / fGL  # 1-r >= 16/39
print("r lower bound 16/39 =", float(r_guide_left), " upper 23/39 =", float(r_guide_right))
guide_window = (max(fRLO, r_guide_left), min(fRHI, r_guide_right))
print("guide-guarantee window inside [0.15,0.85]:", [float(x) for x in guide_window])

print("\n=== Swap guarantee: in-place and swapped label sets disjoint with |.|>=14 ===")
# in-place label coefficient r*ALpos - (1-r)*AR ; AL,AR in [26,30]
# r <= 1/2 region: in-place <=0, magnitude min = |max in-place| = (1-r)*26 - r*30 (largest, closest to zero)
# swapped >=0: swapped = r*AR - (1-r)*AL ; min swapped = r*26 - (1-r)*30
r_low_zero = fAL / (fAL + fAH)            # below this swapped stays positive: 26/56
r_high_zero = fAH / (fAL + fAH)           # above this in-place stays negative: 30/56
print("zero-crossing points 26/56 =", float(r_low_zero), " 30/56 =", float(r_high_zero))
# low-r guarantee: |max in-place|>=14  -> (1-r)*26 - r*30 >= 14 -> r <= 12/56
r_low_guarantee = (fAL - fLQ) / (fAL + fAH)
# high-r guarantee: min swapped >=14 -> r*26 - (1-r)*30 >= 14 -> r >= 44/56
r_high_guarantee = (fAH + fLQ) / (fAL + fAH)
print("low-r swap boundary 12/56 =", float(r_low_guarantee))
print("high-r swap boundary 44/56 =", float(r_high_guarantee))
swap_window_low = (fRLO, r_low_guarantee)
swap_window_high = (r_high_guarantee, fRHI)
print("swap-guarantee windows:", [float(x) for x in swap_window_low], [float(x) for x in swap_window_high])

print("\n=== Intersection of the two guarantee windows ===")
def intersect(a, b):
    lo = max(a[0], b[0]); hi = min(a[1], b[1])
    return (lo, hi) if lo <= hi else None
both_low = intersect(guide_window, swap_window_low)
both_high = intersect(guide_window, swap_window_high)
print("low side:", both_low and [float(x) for x in both_low])
print("high side:", both_high and [float(x) for x in both_high])

print("\n=== Pareto candidates ===")
# Swap retained, maximize weak guide: r = 11/14 on high side (and 3/14 low side)
for r in (r_low_guarantee, r_high_guarantee):
    weak = float(min(r * fGL, (1 - r) * fGL))
    print(f"swap-priority r={float(r):.6f}: weak guide worst case = {weak:.4f} DN, shortfall vs 16 = {GUIDE_REQ-weak:.4f}")
# Guides retained, maximize swap margin: edges of guide window nearest the extremes
for r in (guide_window[0], guide_window[1]):
    # worst-case |label| over both placements at that r (min absolute coefficient)
    worst_inplace = min(abs(r*fAL-(1-r)*fAH), abs(r*fAH-(1-r)*fAL))
    print(f"guide-priority r={float(r):.6f}: worst |label| = {float(worst_inplace):.4f} DN, shortfall vs 14 = {14-float(worst_inplace):.4f}")

print("\n=== Adopted setting r = 11/14 ===")
r = r_high_guarantee
print("r =", float(r), " 1-r =", float(1-r))
print("left guide range:", [float(r*fGL), float(r*fGH)])
print("right guide range:", [float((1-r)*fGL), float((1-r)*fGH)])
weak = min(r*fGL, (1-r)*fGL)
print("weak guide (right arm) worst case:", float(weak), "margin vs 16:", float(weak-fGQ))
# label envelopes at adopted r
inplace_lo = float(r*fAL - (1-r)*fAH); inplace_hi = float(r*fAH - (1-r)*fAL)
swap_lo = float(r*fAL - (1-r)*fAH); swap_hi = float(r*fAH - (1-r)*fAL)
print("in-place label envelope:", [inplace_lo, inplace_hi])
print("swapped  label envelope:", [swap_lo, swap_hi])

print("\n=== Tap r estimates (raw integer gray codes, dark subtracted, half-code tol) ===")
visits = {
    "R12": (132, 56, 30),
    "R13": (132, 56, 30),
    "R14": (56, 132, 30),
    "R15": (94, 94, 30),
    "R17": (132, 56, 30),
    "R19": (138, 50, 30),
}
for tag, (lcode, rcode, d) in visits.items():
    L, R, D = F(lcode), F(rcode), F(d)
    r_hat = (L - D) / ((L - D) + (R - D))
    # half-code worst-case bounds: numerator n=L-D, denominator q=(L-D)+(R-D)
    n = L - D; q = (L - D) + (R - D)
    r_min = (n - 2*fTOL) / q          # n-1 over q
    r_max = (n + fTOL) / (q - fTOL)  # n+0.5 over q-0.5
    print(f"{tag}: L={lcode} R={rcode} D={d}  r_hat={float(r_hat):.6f}  half-code band=[{float(r_min):.6f},{float(r_max):.6f}]  width={float(r_max-r_min):.6f}")
