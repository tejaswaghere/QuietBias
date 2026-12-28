import pytest

from benchmarks.isot import audit, inspect_split


def test_preflight(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text('title,text,label\nx,"Pune (Reuters) - hi, there",a\ny,word,b\n')
    test.write_text('title,text,label\nx,"pune (REUTERS) - Hi,   there",b\nz,WORD,a\n')
    report = audit(train, test)
    assert report["train"]["credit_counts"] == {"a": 1, "b": 0}
    assert report["conflicting_articles"] == 1
    assert report["overlap"] == {"article": 1, "body": 2}
    assert report["status"] == "review_overlap"
    assert "Pune" not in str(report)
    test.write_text("title,text,label\nx,new,a\ny,different,b\n")
    assert audit(train, test)["status"] == "no_exact_overlap"
    assert inspect_split(test)[0]["credit_fisher_p"] is None


@pytest.mark.parametrize(
    "rows",
    [
        "text,title\ny,x",
        "title,text,label\na,,1",
        "title,text,label\na,b,1\na,b,0",
        "title,text,label\na,b,1",
        "title,text,label\na,b,1,2",
    ],
)
def test_refuse_bad_split(tmp_path, rows):
    path = tmp_path / "bad.csv"
    path.write_text(rows)
    with pytest.raises(ValueError):
        inspect_split(path)
