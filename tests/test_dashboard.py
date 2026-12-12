"""Run the real dashboard against disposable artifacts."""
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from src import train_model as model


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    for name in ("MODEL", "BOOST", "METRICS"):
        monkeypatch.setattr(model, name, tmp_path / getattr(model, name).name)
    model.train_and_save(model.DATA, model.MODEL, model.METRICS)
    return AppTest.from_file(str(model.ROOT / "app.py"), default_timeout=30)


def test_two_demo_dates_and_models(dashboard):
    app = dashboard.run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 24
    assert app.metric[0].value == "1 126"
    app.date_input[0].set_value(date(2026, 10, 31))
    app.radio[1].set_value("Весь период").run()
    assert app.metric[0].value == "806"
    assert any("1344" in c.value for c in app.caption)
    app.radio[0].set_value("Градиентный бустинг")
    app.toggle[0].set_value(True)
    app.selectbox[0].select(date(2026, 10, 26))
    app.checkbox[0].check().run()
    assert not app.exception and not app.error
    assert app.warning and app.metric[0].value == "907"
    assert app.table[0].value.iloc[2, 0] == "4.19"


def test_invalid_artifacts_show_instructions(dashboard):
    model.MODEL.write_bytes(b"invalid")
    app = dashboard.run()
    assert not app.exception and "src.train_model" in app.error[0].value
    model.METRICS.write_text("{}", encoding="utf-8")
    app.run()
    assert not app.exception and "src.train_model" in app.error[0].value


def test_defense_numbers(dashboard):
    app = dashboard.run()
    assert "18:00" in app.metric[1].label and app.metric[1].value.startswith("115 ")
    app.date_input[0].set_value(date(2026, 10, 31)).run()
    assert "13:00" in app.metric[1].label
    assert app.dataframe[0].value.iloc[11:17, 1].tolist() == [65, 78, 81, 81, 74, 67]
    app.checkbox[0].check().run()
    assert app.metric[0].value == "805"
    app.radio[0].set_value("Градиентный бустинг").run()
    assert app.metric[0].value == "907"
    app.checkbox[0].uncheck().run()
    assert app.metric[0].value == "822"
    app.number_input[0].set_value(2.5).run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 24
