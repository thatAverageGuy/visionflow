from tools.track_mot import load_sequence, match_events


def test_match_events_one_to_one_within_tolerance():
    truth = [dict(line="v", direction="a", time=1.0), dict(line="v", direction="a", time=5.0)]
    pred = [dict(line="v", direction="a", time=1.2), dict(line="v", direction="a", time=1.3),
            dict(line="v", direction="b", time=5.0)]
    result = match_events(truth, pred, 1.0)
    assert result["v/a"] == dict(truth=2, predicted=2, matched=1, missed=1, extra=1, median_offset_s=result["v/a"]["median_offset_s"])
    assert abs(result["v/a"]["median_offset_s"]-.2) < 1e-9
    assert result["v/b"]["extra"] == 1


def test_load_sequence_reads_mot15_and_filters_mot20_rows(tmp_path):
    for name, rows in {"MOT15SEQ": ["1,1,10,20,5,10,1,4.4,5.5,0"],
                       "MOT20SEQ": ["1,1,10,20,5,10,1,1,0.9", "1,2,0,0,5,5,0,1,1", "1,3,0,0,5,5,1,7,1"]}.items():
        (tmp_path / name / "gt").mkdir(parents=True)
        (tmp_path / name / "img1").mkdir()
        (tmp_path / name / "gt" / "gt.txt").write_text("\n".join(rows))
        (tmp_path / name / "seqinfo.ini").write_text("[Sequence]\nframeRate=25\n")
        _, fps, truth = load_sequence(tmp_path / name)
        assert fps == 25 and truth[1] == [(1, (10.0, 20.0, 15.0, 30.0))]
