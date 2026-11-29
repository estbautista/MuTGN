def window_label(start_ts, window_size, ground_truth_intervals):
    """
    A window is abnormal if it intersects at least one abnormal interval.

    Window:
        [start_ts, start_ts + window_size)

    Ground-truth interval:
        [t_init, t_end)
    """
    end_ts = start_ts + window_size

    for t_init, t_end in ground_truth_intervals:
        if start_ts < t_end and t_init < end_ts:
            return 1

    return 0
