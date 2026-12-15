"""Explicit cross-backend exact-token acceptance using the frozen v2 golden.

Model/tokenizer/input/decoding equality and zero token/text/EOS differences are
unchanged. Complete, readable runtime identities are mandatory on both sides;
different implementation hashes are retained as provenance, not equated.
The original same-build gate remains available and unmodified.
"""

import re
import sys
import model_exact_token_gate as gate

STRICT_COMPARE = gate.compare_identity
IMPLEMENTATION_HASHES = {
    "infinilm_source_sha256",
    "infinicore_python_source_sha256",
    "infinilm_extension_sha256",
    "libinfiniop_sha256",
    "libinfinicore_cpp_api_sha256",
}


def compare_portable_identity(expected, actual):
    strict = STRICT_COMPARE(expected, actual)
    rows = []
    for original in strict["checks"]:
        row = dict(original)
        name = row["name"]
        if name in IMPLEMENTATION_HASHES:
            row["same_build"] = row["passed"]
            row["passed"] = all(
                isinstance(row[k], str) and re.fullmatch("[0-9a-f]{64}", row[k]) is not None
                for k in ("expected", "actual")
            )
            row["rule"] = (
                "Both immutable implementation hashes present; equality recorded separately"
            )
        elif name.endswith("_source_status"):
            row["passed"] = row["expected"] == row["actual"] == "complete"
        elif name.endswith("_source_required_checks"):
            row["passed"] = (
                bool(row["expected"])
                and bool(row["actual"])
                and row["expected"] == row["actual"]
                and all(v is True for v in row["actual"].values())
            )
        elif name.endswith("_status"):
            allowed = {"imported", "loaded", "resolved", "multiple_loaded", "multiple_resolved"}
            row["passed"] = row["expected"] in allowed and row["actual"] in allowed
        rows.append(row)
    assert IMPLEMENTATION_HASHES <= {row["name"] for row in rows}
    return dict(
        policy="cross_backend_exact_output_v1",
        passed=all(r["passed"] for r in rows),
        checks=rows,
        failed_checks=[r["name"] for r in rows if not r["passed"]],
        original_same_build_comparison=strict,
    )


if __name__ == "__main__":
    if "--identity-policy" not in sys.argv:
        raise SystemExit("explicit --identity-policy cross_backend_exact_output_v1 is required")
    index = sys.argv.index("--identity-policy")
    if index + 1 >= len(sys.argv) or sys.argv[index + 1] != "cross_backend_exact_output_v1":
        raise SystemExit("unsupported identity policy")
    del sys.argv[index : index + 2]
    if "--capture-reference" in sys.argv:
        raise SystemExit("portable validation never captures or replaces a golden")
    gate.compare_identity = compare_portable_identity
    raise SystemExit(gate.main())
