from pathlib import Path
from src.common.power import parse_file


def test_parse_sample():
    df = parse_file(str(Path(__file__).parent / "fixtures/powermetrics_sample.txt"))
    assert len(df) == 2
    assert df.combined_mW.tolist() == [847.0, 10500.0]
    assert abs(df.elapsed_ms.iloc[1] - 201.02) < 1e-9
    assert df.timestamp.iloc[0] > 1.7e9
