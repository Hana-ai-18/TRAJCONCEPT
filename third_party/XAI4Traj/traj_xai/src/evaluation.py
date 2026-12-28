def ap_at_k(y_true, relevant_class, k):
    if k > len(y_true):
        k = len(y_true)

    num_relevant = 0
    score_sum = 0.0

    for i in range(k):
        if str(y_true[i]) != relevant_class:
            num_relevant += 1
            precision_at_i = num_relevant / (i + 1)
            score_sum += precision_at_i

    ap_k = score_sum / min(num_relevant, k) if num_relevant > 0 else 0.0
    return ap_k
