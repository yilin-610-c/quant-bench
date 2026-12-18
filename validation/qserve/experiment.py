"""Compatibility entry point. Prefer python -m qkbench.agent.qserve."""
from qkbench.agent.qserve.experiment import (
    deadline, feedback, main, measure, put, request, run, safe_error,
)

if __name__ == "__main__":
    main()
