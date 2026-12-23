import io
from pathlib import Path

import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from helpers import campaign

APP = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")
STRUCTURAL = "statsmodels (maximum likelihood)"


def start():
    return AppTest.from_file(APP, default_timeout=120).run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_sample_data_analysis_and_placebo():
    app = start()
    app.sidebar.selectbox[1].set_value(STRUCTURAL)
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error
    assert [s.value for s in app.success] == ["The campaign probably worked."]
    assert [t.label for t in app.tabs] == ["Answer", "Charts", "Placebo test", "Checks", "Report"]
    button(app, "Run placebo test").click().run()
    assert not app.exception
    assert any("observations earlier" in m.value for m in list(app.success) + list(app.error))


@pytest.mark.parametrize("source", ["Website redesign (synthetic, true effect zero)"])
def test_second_sample_dataset(source):
    app = start()
    app.sidebar.selectbox[0].set_value(source).run()
    app.sidebar.selectbox[1].set_value(STRUCTURAL)
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error


def test_generated_data():
    app = start()
    app.sidebar.radio[0].set_value("Generate synthetic data").run()
    app.sidebar.selectbox[0].set_value(STRUCTURAL)
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error


def upload(monkeypatch, content):
    """AppTest has no file uploader, so hand the app the bytes directly."""
    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *a, **k: io.BytesIO(content))
    app = start()
    app.sidebar.radio[0].set_value("Upload CSV").run()
    return app


def test_uploaded_csv(monkeypatch):
    app = upload(monkeypatch, campaign(effect=10).to_csv(index=False).encode())
    app.sidebar.date_input[0].set_value(campaign()["date"].iloc[90].date())
    app.sidebar.multiselect[0].set_value(["x"])
    app.sidebar.selectbox[2].set_value(STRUCTURAL)
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error
    assert [s.value for s in app.success] == ["The campaign probably worked."]


@pytest.mark.parametrize("content, message", [
    (b"", "Could not read"),
    (b"date,y\n2024-01-01,1\n2024-01-02,2\n2024-01-09,3\n", "gap"),
    (b"date,y\nsoon,1\nlater,2\n", "not dates"),
    (b"date\n2024-01-01\n", "at least a date column"),
])
def test_bad_upload_shows_a_message(monkeypatch, content, message):
    app = upload(monkeypatch, content)
    assert not app.exception
    assert message in app.error[0].value


def test_short_history_shows_a_message(monkeypatch):
    app = upload(monkeypatch, campaign().head(30).to_csv(index=False).encode())
    button(app, "Run analysis").click().run()
    assert not app.exception
    assert "at least 28" in app.error[0].value
