"""Translate SHAP contributions + raw student values into structured Risk Flags.

A flag is only raised when BOTH conditions hold:
  1. the student's raw feature values show the risk condition (e.g. tuition NOT
     up to date, low approved-unit ratio), and
  2. the model attributes a positive SHAP contribution to the related features.
The flag's severity is derived directly from those SHAP contributions, expressed
in "risk points" (1 point = +1 percentage point of predicted dropout probability).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

FINANCIAL_TUITION = "FINANCIAL_TUITION"
ACADEMIC_SEM1_FAILURE = "ACADEMIC_SEM1_FAILURE"
ACADEMIC_SEM2_DECLINE = "ACADEMIC_SEM2_DECLINE"
SOCIOECONOMIC_VULNERABILITY = "SOCIOECONOMIC_VULNERABILITY"
SPECIAL_SUPPORT_NEEDED = "SPECIAL_SUPPORT_NEEDED"

ALL_FLAGS = [FINANCIAL_TUITION, ACADEMIC_SEM1_FAILURE, ACADEMIC_SEM2_DECLINE,
             SOCIOECONOMIC_VULNERABILITY, SPECIAL_SUPPORT_NEEDED]

FLAG_LABELS = {
    FINANCIAL_TUITION: "Financial / tuition hold",
    ACADEMIC_SEM1_FAILURE: "1st-semester academic failure",
    ACADEMIC_SEM2_DECLINE: "2nd-semester academic decline",
    SOCIOECONOMIC_VULNERABILITY: "Socio-economic vulnerability",
    SPECIAL_SUPPORT_NEEDED: "Special support needed",
}

POINTS_PER_PROBABILITY = 100.0
DEFAULT_MIN_FLAG_SEVERITY = 3.0       # risk points
LOW_GRADE = 11.0                      # grades are on a 0-20 scale, pass mark 10
LOW_APPROVAL_RATIO = 0.60
NON_TRADITIONAL_AGE = 25

_SEM1 = ["Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
         "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
         "Curricular units 1st sem (credited)", "Curricular units 1st sem (without evaluations)"]
_SEM2 = [f.replace("1st sem", "2nd sem") for f in _SEM1]
_PARENTAL = ["Mother's qualification", "Father's qualification",
             "Mother's occupation", "Father's occupation"]
_MACRO = ["Unemployment rate", "Inflation rate", "GDP"]


@dataclass
class RiskFlag:
    flag: str
    label: str
    severity: float                 # risk points (SHAP x 100)
    shap_sum: float                 # probability units
    rationale: str
    contributors: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _ratio(approved: float, enrolled: float) -> float:
    return approved / enrolled if enrolled > 0 else 0.0


def _pos(shap: dict, feature: str) -> float:
    return max(float(shap.get(feature, 0.0)), 0.0)


def _contrib(values: dict, shap: dict, features: list[str]) -> list[dict]:
    items = [{"feature": f, "value": float(values[f]), "shap": float(shap[f])}
             for f in features if _pos(shap, f) > 0]
    return sorted(items, key=lambda c: -c["shap"])


def _build(flag: str, features: list[str], values: dict, shap: dict, why: str,
           min_severity: float) -> RiskFlag | None:
    contributors = _contrib(values, shap, features)
    total = sum(c["shap"] for c in contributors)
    severity = total * POINTS_PER_PROBABILITY
    if severity < min_severity:
        return None
    top = ", ".join(f"{c['feature']} = {c['value']:g} (+{c['shap'] * 100:.1f})" for c in contributors[:3])
    return RiskFlag(flag, FLAG_LABELS[flag], round(severity, 3), round(total, 5),
                    f"{why} Top drivers: {top}.", contributors)


def extract_risk_flags(values: dict, shap: dict,
                       min_severity: float = DEFAULT_MIN_FLAG_SEVERITY) -> list[RiskFlag]:
    """values: original feature -> raw value; shap: original feature -> SHAP (prob units)."""
    flags: list[RiskFlag | None] = []

    # --- FINANCIAL_TUITION ---------------------------------------------------
    fin = []
    if values["Tuition fees up to date"] == 0:
        fin.append("Tuition fees up to date")
    if values["Debtor"] == 1:
        fin.append("Debtor")
    if fin:
        why = "Tuition fees are not up to date" if "Tuition fees up to date" in fin else "Student is a debtor"
        if len(fin) == 2:
            why = "Tuition fees are overdue and the student is flagged as a debtor."
        else:
            why += "."
        flags.append(_build(FINANCIAL_TUITION, fin, values, shap, why, min_severity))

    # --- ACADEMIC (1st / 2nd semester) --------------------------------------
    r1 = _ratio(values["Curricular units 1st sem (approved)"], values["Curricular units 1st sem (enrolled)"])
    g1 = values["Curricular units 1st sem (grade)"]
    if r1 < LOW_APPROVAL_RATIO or 0 < g1 < LOW_GRADE:
        flags.append(_build(
            ACADEMIC_SEM1_FAILURE, _SEM1, values, shap,
            f"Only {values['Curricular units 1st sem (approved)']:g} of "
            f"{values['Curricular units 1st sem (enrolled)']:g} 1st-semester units approved "
            f"(grade {g1:.1f}).", min_severity))

    r2 = _ratio(values["Curricular units 2nd sem (approved)"], values["Curricular units 2nd sem (enrolled)"])
    g2 = values["Curricular units 2nd sem (grade)"]
    grade_drop = g1 > 0 and g2 < g1 - 1.0
    ratio_drop = r2 < r1 - 0.20
    if r2 < LOW_APPROVAL_RATIO or 0 < g2 < LOW_GRADE or grade_drop or ratio_drop:
        trend = " Performance is declining versus 1st semester." if (grade_drop or ratio_drop) else ""
        flags.append(_build(
            ACADEMIC_SEM2_DECLINE, _SEM2, values, shap,
            f"Only {values['Curricular units 2nd sem (approved)']:g} of "
            f"{values['Curricular units 2nd sem (enrolled)']:g} 2nd-semester units approved "
            f"(grade {g2:.1f}).{trend}", min_severity))

    # --- SOCIOECONOMIC_VULNERABILITY ----------------------------------------
    soc = []
    if values["Displaced"] == 1:
        soc.append("Displaced")
    if values["Scholarship holder"] == 0:
        soc.append("Scholarship holder")
    soc += [f for f in _PARENTAL + _MACRO if _pos(shap, f) > 0]
    if soc:
        notes = []
        if "Displaced" in soc: notes.append("student is displaced from home")
        if "Scholarship holder" in soc: notes.append("no scholarship support")
        if any(f in soc for f in _PARENTAL): notes.append("parental background raises risk")
        if any(f in soc for f in _MACRO): notes.append("macro-economic pressure")
        flags.append(_build(SOCIOECONOMIC_VULNERABILITY, soc, values, shap,
                            "Socio-economic pressure: " + "; ".join(notes) + ".", min_severity)
                     if notes else None)

    # --- SPECIAL_SUPPORT_NEEDED ---------------------------------------------
    spec = []
    if values["Educational special needs"] == 1:
        spec.append("Educational special needs")
    if values["International"] == 1:
        spec.append("International")
    if values["Age at enrollment"] >= NON_TRADITIONAL_AGE:
        spec.append("Age at enrollment")
    if spec:
        notes = []
        if "Educational special needs" in spec: notes.append("educational special needs")
        if "International" in spec: notes.append("international student")
        if "Age at enrollment" in spec: notes.append(f"non-traditional age ({values['Age at enrollment']:g})")
        flags.append(_build(SPECIAL_SUPPORT_NEEDED, spec, values, shap,
                            "Needs tailored support: " + ", ".join(notes) + ".", min_severity))

    return sorted((f for f in flags if f is not None), key=lambda f: -f.severity)


def unmapped_risk(shap: dict, flags: list[RiskFlag]) -> float:
    """Positive SHAP (risk points) not explained by any extracted flag."""
    used = {c["feature"] for f in flags for c in f.contributors}
    return sum(v for k, v in shap.items() if v > 0 and k not in used) * POINTS_PER_PROBABILITY
