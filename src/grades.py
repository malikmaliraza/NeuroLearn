"""Grades and GPA. The scale is editable per student on the Settings page."""

# [letter, minimum percentage, grade points] - highest first
DEFAULT_SCALE = [["A", 85, 4.0], ["B+", 80, 3.5], ["B", 75, 3.0], ["C+", 70, 2.5], ["C", 60, 2.0], ["F", 0, 0.0]]


def grade_for(pct, scale=DEFAULT_SCALE):
    """Return (letter, grade points) for a percentage; (None, None) if unknown."""
    if pct is None or pct != pct:
        return None, None
    for letter, minimum, points in sorted(scale, key=lambda r: -r[1]):
        if pct >= minimum:
            return letter, float(points)
    return scale[-1][0], float(scale[-1][2])


def passing_mark(scale=DEFAULT_SCALE):
    """Lowest percentage that earns more than 0 grade points."""
    passing = [r[1] for r in scale if r[2] > 0]
    return min(passing) if passing else 50


def gpa(rows):
    """rows: iterable of (credit_hours, grade_points); ignores rows without points."""
    rows = [(c, p) for c, p in rows if p is not None and c]
    total = sum(c for c, _ in rows)
    return sum(c * p for c, p in rows) / total if total else None
