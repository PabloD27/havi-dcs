import havi_dcs


def test_version_defined() -> None:
    assert isinstance(havi_dcs.__version__, str)
    assert len(havi_dcs.__version__) > 0