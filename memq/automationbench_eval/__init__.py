"""AutomationBench integration without import-time benchmark dependencies."""

# Import concrete helpers from ``adapter`` or ``reflection_diagnostics``. Keeping
# this package initializer empty lets the generic VPI critic use the pure public
# diagnostics validator without importing AutomationBench's runtime stack.
__all__: list[str] = []
