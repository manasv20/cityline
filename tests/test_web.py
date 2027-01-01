from cityline import web


def test_one_visitor_cannot_start_calls_without_limit():
    web.recent.clear()
    started = [web.allowed("1.2.3.4", now=100) for _ in range(web.CALLS_PER_MINUTE + 1)]
    assert started == [True] * web.CALLS_PER_MINUTE + [False]
    assert web.allowed("1.2.3.4", now=161)
