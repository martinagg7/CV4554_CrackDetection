"""Severity rules against the team table (configs/severity.yaml)."""

from crackseg.config import load_config
from crackseg.severity import SeverityRules

R = SeverityRules(load_config("configs/severity.yaml"))


def test_table():
    cases = [("concrete", 0.29, "minor"), ("concrete", 0.3, "minor"), ("concrete", 0.31, "moderate"),
             ("concrete", 0.6, "moderate"), ("concrete", 0.61, "severe"),
             ("asphalt", 6.0, "minor"), ("asphalt", 19.0, "moderate"), ("asphalt", 19.5, "severe"),
             ("masonry", 5.0, "minor"), ("masonry", 15.1, "severe"),
             ("stone", 1.0, "minor"), ("stone", 5.0, "moderate"), ("stone", 5.01, "severe"),
             ("ceramic", 0.2, "minor"), ("ceramic", 1.0, "moderate"), ("ceramic", 1.2, "severe"),
             ("steel", 0.01, "evaluation_required"), ("steel", 3.0, "evaluation_required"),
             ("uncertain", 0.2, "minor"), ("uncertain", 0.5, "moderate"), ("uncertain", 0.7, "severe")]
    for mat, w, want in cases:
        got = R.grade(w, mat)
        assert got == want, (mat, w, got, want)
    assert R.rule_for("uncertain")[0] == [0.2, 0.6]


if __name__ == "__main__":
    test_table()
    print("ok")
