from adaptivelab.monitoring.drift import CUSUM, PageHinkley


def test_page_hinkley_detects_drop():
    detector = PageHinkley(threshold=3.0)
    alerts = [detector.update(0.5) for _ in range(30)]
    alerts += [detector.update(0.0) for _ in range(40)]
    assert any(alert.detected for alert in alerts)


def test_cusum_detects_a_rise():
    detector = CUSUM(threshold=1.0)
    alerts = [detector.update(0.2) for _ in range(10)] + [detector.update(1.5) for _ in range(20)]
    assert any(alert.detected for alert in alerts)
