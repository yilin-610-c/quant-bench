"""Combine observations only after all applicable checks; no new numeric policy."""


def case_verdict(numerical, mutations=None, *, scope="current call before/after"):
    checked = mutations is not None
    immutable = not mutations if checked else None
    result = dict(numerical)
    result.update(numerical=dict(numerical), immutability={
        "status": ("pass" if immutable else "fail") if checked else "not_checked",
        "scope": scope, "mutations": list(mutations or [])})
    result["passed"] = bool(numerical["passed"] and immutable is not False)
    result["failure_category"] = "input_mutation" if immutable is False else numerical.get("failure_category")
    result["verdict"] = "pass" if result["passed"] else "fail"
    return result
