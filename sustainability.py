def score(fert, rain):
    return max(0, 100 - fert*0.3 - rain*0.02)
