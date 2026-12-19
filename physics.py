def carnot_efficiency(hot_k, cold_k):
    if hot_k <= 0 or cold_k <= 0 or hot_k <= cold_k:
        return None
    return 1.0 - cold_k / hot_k
