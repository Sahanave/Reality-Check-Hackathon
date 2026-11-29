def biased_grasp_executed(rows):
    return any(row[3] == "injected_grasp" and row[1][-1] < 1.0 for row in rows)
