"""
Prometheus metrics scaffold (optional).
"""

try:
    from prometheus_client import Counter, Histogram
    HAVE_PROM = True
except Exception:
    HAVE_PROM = False


if HAVE_PROM:
    REQUESTS = Counter("ra9_requests_total", "Total requests")
    EVAL_LATENCY = Histogram("ra9_eval_latency_ms", "Evaluation latency (ms)")
else:
    class _Nop:
        def labels(self, *args, **kwargs):
            return self
        def observe(self, *args, **kwargs):
            return None
        def inc(self, *args, **kwargs):
            return None
    REQUESTS = _Nop()
    EVAL_LATENCY = _Nop()


