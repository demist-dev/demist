# dependencies
import demist


def test_namespace() -> None:
    assert callable(demist.nro45m.qlook.otf)
    assert callable(demist.nro45m.qlook.psw)
