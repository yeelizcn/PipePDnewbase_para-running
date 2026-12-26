"""Prefill 和 re-Prefill 共用的 P→D 相邻组合并。"""


def merge_outgoing(ranges, timeline, *, launch_seconds, max_group_bytes):
    """先按三组判据扫描至收敛，再按全链路完成时间试合并一次尾组。"""
    while True:
        rows, finish = timeline(ranges)
        for k in range(len(rows) - 2):
            if (rows[k + 2].compute_started_at - rows[k].transfer_started_at < launch_seconds
                    and rows[k].byte_size + rows[k + 1].byte_size <= max_group_bytes):
                ranges[k:k + 2] = [(rows[k].start, rows[k + 1].end)]
                break  # 更新整条时间线，从第一组重新扫描。
        else:
            break

    # 尾部没有 k+2。用同一时间模型比较等待末层 KV 的代价与省下的启动开销。
    if (len(rows) >= 2 and launch_seconds > 0
            and rows[-2].byte_size + rows[-1].byte_size <= max_group_bytes):
        candidate = ranges[:-2] + [(rows[-2].start, rows[-1].end)]
        merged_rows, merged_finish = timeline(candidate)
        if merged_finish < finish:
            return merged_rows, merged_finish
    return rows, finish
