"""Evidence labels and limit texts, in one place (docs/app_design.md sec. 6)."""

FIELD = "Field-tested"
CHECKED = "Checked"
MODEL = "Model"
OUTSIDE = "Outside checked range"

MEANING = {
    FIELD: "Compared with field data the model did not see.",
    CHECKED: "Compared with published data, or a method check on synthetic cases.",
    MODEL: "Physics prediction with no direct field comparison.",
    OUTSIDE: "The inputs go beyond what has been tested, so treat the answer as indicative only.",
}

ON_UPPER = "ON upper limit −3.0 V is from SAES-X-400, because SAEP-333 gives no ON maximum."
OVER = "Over-protection is governed by −1.15 V IR-free."
REMOTE_BED = "The anode bed is treated as remote earth in the potential profile."
COUPON_NOTE = ("SAEP-333 Table 1 note 6 sets −0.85 V coupon OFF for FBE in sabkha. It is a coupon reading, and the model's "
               "IR-free pipe potential is only compared with it.")
FREE_CORROSION = ("With every station off the line sits at the model's free-corrosion potential. The model gives almost the same value in every soil, "
                  "so it does not represent the differences in native potential measured in the field, or the long-line cells they drive.")
SABKHA_SOURCE =("Dakwar et al. 2026 Tables 4-6 (Aramco guideline proposal): ρ < 20 Ω·m is a corrosivity class with sabkha "
                 "as its example, so it does not define sabkha.")

# docs/app_design.md sec. 23 (no internal codes on the pages): the 'low' coating band (P10 of coating resistance, the design value)
CAUTIOUS = "Cautious coating (worse than 9 in 10)"
CAUTIOUS_LC = "cautious coating (worse than 9 in 10)"
