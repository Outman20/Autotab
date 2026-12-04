from autotab.summary import summarize_report

def test_summarize_report_returns_none_when_model_missing():
    result = summarize_report("# Test report", model="model-that-does-not- \
    exist")

    assert result is None
    